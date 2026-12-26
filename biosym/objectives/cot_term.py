import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.model.actuators import metabolics
from biosym.objectives.base_objective import BaseObjective


def _find_muscle_member(model):
    """Return (member, state_start, const_start) of the Hill-type muscle model."""
    acts = model.actuators
    if hasattr(acts, "_member_slices"):
        for m, s0, _, c0, _ in acts._member_slices():
            if callable(getattr(m, "muscle_equations", None)):
                return m, s0, c0
        raise ValueError("cot_term: the model has no Hill-type muscles.")
    if callable(getattr(acts, "muscle_equations", None)):
        return acts, 0, 0
    raise ValueError("cot_term: the model has no Hill-type muscles.")


def _replace_fractions(fractions, names, changed):
    """
    Replace the fast-twitch fraction of single muscles.

    Parameters
    ----------
    fractions : jax.Array
        One fraction per muscle.
    names : list of str
        Muscle names, with or without a ``_r`` / ``_l`` suffix.
    changed : dict
        New fractions by muscle name without the suffix.

    Returns
    -------
    jax.Array
        The fractions with the changed values. Raises ``KeyError`` for a name the model does not have and ``ValueError`` for
        a fraction outside [0, 1].
    """
    stems = [n[:-2] if n.endswith(("_r", "_l")) else n for n in names]
    unknown = sorted(set(changed) - set(stems))
    if unknown:
        raise KeyError(f"cot_term: no muscle named {unknown} (fast_twitch_by_muscle, names without _r/_l).")
    if not all(0.0 <= float(v) <= 1.0 for v in changed.values()):
        raise ValueError("cot_term: fast-twitch fractions must lie in [0, 1].")
    return jnp.asarray([float(changed.get(s, f)) for s, f in zip(stems, fractions.tolist(), strict=True)], dtype=fractions.dtype)


class Objective(BaseObjective):
    """
    Cost of transport from the smooth Bhargava model (``bhargavaact``; the module docstring of
    `biosym.model.actuators.metabolics` lists how it differs from the nominal model), or the Umberger et al. (2010) model
    (``metabolic_model: umberger``, not smooth: for evaluating a solution, not for optimising).

    ``CoT = ((mean_t sum_m Edot_m) / m + 1 W/kg) / (speed * g)``, the objective
    being ``log(CoT)`` (``exponent: log``) or ``CoT ** exponent``. The +1 W/kg is
    the basal rate of the BioMAC toolbox. Fibre velocity is the backward
    difference of the normalised fibre length between nodes, evaluated with the
    muscle state at the end of the interval, as in the muscle equations of the
    dynamics constraint. (The toolbox and biosym up to 0.2.2 take the state at
    the start of the interval, a forward difference.)

    Inputs follow ``getMetabolicRate_pernode`` of the toolbox, not biosym's native
    muscle variables: the toolbox passes the contractile-element length *along the
    tendon* ``s`` (``Lce = sqrt(s^2 + sin(alpha0)^2)``, ``s = Lce`` for
    ``alpha0 < 0.01``) and its difference ``sdot``, and the
    contractile-element force ``Fmax (a F1 F2 cos(alpha) + 0.001 sdot)``. A periodic
    problem is evaluated over all ``nnodes_dur - 1`` intervals, the last one ending
    on the wrap node, with ``h = dur / (nnodes_dur - 1)``.

    Needs a periodic problem with a ``speed`` global and a Hill-type muscle
    model (the contractile-element force-length width is read from it). A
    rigid-tendon `MujocoMuscle` has no fibre-length state: its ``get_lce`` gives
    the fibre length and velocity from ``q`` and ``qd`` (analytic velocity, at the
    end of each interval), the force is its active force ``fmax a FL FV``, and
    ``gamma`` is matched to MuJoCo's force-length curve (see its module docstring).

    Parameters
    ----------
    epsilon : float, optional
        Smoothing of the max/min operators in the model. Default 1e-3.
    metabolic_model : {"bhargavaact", "umberger"}, optional
        Energy model. ``"umberger"`` is the non-smooth post-processing model of the toolbox. Default ``"bhargavaact"``.
    exponent : float or "log", optional
        Default "log".
    lengthening_heat : bool, optional
        ``False`` drops the lengthening term of the Bhargava shortening-lengthening heat, so lengthening is free and earns
        no heat (see `metabolics.bhargava_act_rate`, whose heat is corrected against the toolbox's). Default True.
    epsilon_work : float, optional
        Smoothing of the work term of the Bhargava rate alone, in W (see `metabolics.bhargava_act_rate`). Default: ``epsilon``.
    fast_twitch : float, optional
        Fast-twitch fibre fraction of every muscle, replacing the toolbox's per-muscle table. Default: the table.
    fast_twitch_by_muscle : dict, optional
        Fast-twitch fibre fraction of single muscles, for example ``{soleus: 0.27}``. Names are given without ``_r`` / ``_l`` and
        change both sides; the other muscles keep their value. Not together with ``fast_twitch``.
    """

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings
        # All node blocks of the problem; one more than nnodes when periodic (the wrap node).
        self.n_nodes = int(settings.get("nnodes_dur", settings["nnodes"]))
        self.epsilon = float(kwargs.get("epsilon", 1e-3))
        self.epsilon_work = self.epsilon if kwargs.get("epsilon_work") is None else float(kwargs["epsilon_work"])
        self.metabolic_model = kwargs.get("metabolic_model", "bhargavaact")
        if self.metabolic_model not in ("bhargavaact", "umberger"):
            raise ValueError("cot_term: metabolic_model must be 'bhargavaact' or 'umberger'.")
        exponent = kwargs.get("exponent", "log")
        self.exponent = exponent if exponent == "log" else float(exponent)

        member, s0, c0 = _find_muscle_member(model)
        if "gamma" not in member.muscle_constants:
            raise ValueError("cot_term needs a Hill-type muscle with a force-length width (gamma), as in Thelen2003 or Gait3dMuscle.")
        self.member = member
        self.s_slice = (s0, s0 + member.get_n_states())
        self.c_slice = (c0, c0 + member.get_n_constants())
        mc = member.muscle_constants
        self.fmax = jnp.asarray(mc["fmax"]).reshape(-1)
        self.lceopt = jnp.asarray(mc["lceopt"]).reshape(-1)
        self.width = jnp.sqrt(jnp.asarray(mc["gamma"]).reshape(-1))
        if "fast_twitch_fraction" in mc:           # the muscle model carries its fibre types (MujocoMuscle: ``fasttwitch``)
            self.FT = jnp.asarray(mc["fast_twitch_fraction"], dtype=float).reshape(-1)
        else:
            self.FT = jnp.asarray(metabolics.fast_twitch_fractions(member.names), dtype=float)
        if kwargs.get("fast_twitch") is not None:
            self.FT = jnp.full_like(self.FT, float(kwargs["fast_twitch"]))
        if kwargs.get("fast_twitch_by_muscle"):
            if kwargs.get("fast_twitch") is not None:
                raise ValueError("cot_term: give fast_twitch or fast_twitch_by_muscle, not both.")
            self.FT = _replace_fractions(self.FT, member.names, kwargs["fast_twitch_by_muscle"])
        self.lengthening_heat = bool(kwargs.get("lengthening_heat", True))
        alpha0 = jnp.asarray(mc["alpha0"]).reshape(-1)
        self.sin_a0 = jnp.sin(alpha0)
        self.penn = alpha0 >= 0.01          # the toolbox treats smaller angles as unpennated
        self.rigid_tendon = callable(getattr(member, "get_lce", None))
        self.lce_idx = None if self.rigid_tendon else np.asarray(member.idx["Lce"])
        self.a_idx = np.asarray(member.idx["a"])
        self.e_idx = np.asarray(member.idx["e"]) if "e" in member.idx else None
        self.vmax = jnp.asarray(mc["vmax"]).reshape(-1) if "vmax" in mc else None
        consts = model.default_constants
        self.mass = float(np.sum(np.asarray(consts.mass)))
        self.gravity = float(np.linalg.norm(np.asarray(consts.g)))
        self.obj_settings = {"constants": consts}

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Log cost of transport, smooth Bhargava energy model.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "n_nodes": self.n_nodes,
            "s_slice": self.s_slice,
            "c_slice": self.c_slice,
            "mass": self.mass,
            "gravity": self.gravity,
            "epsilon": self.epsilon,
            "epsilon_work": self.epsilon_work,
            "rigid_tendon": self.rigid_tendon,
            "metabolic_model": self.metabolic_model,
            "lengthening_heat": self.lengthening_heat,
            "exponent": self.exponent,
        }

    def _bound(self):
        return partial(objfun, model=self.model, settings=self.obj_settings, info=self._get_info(),
                       member=self.member, mc=(self.fmax, self.lceopt, self.width, self.FT, self.sin_a0, self.penn, self.vmax),
                       idx=(self.lce_idx, self.a_idx, self.e_idx))

    def get_objfun(self):
        return jax.jit(self._bound())

    def get_gradient(self):
        return jax.jit(jax.grad(self._bound(), argnums=[0, 1]))


def objfun(states, globals_, model, settings, info, member, mc, idx):
    """
    Cost of transport of a periodic gait.

    Parameters
    ----------
    states : States
        Batched states of all nodes.
    globals_ : Globals
        Provides ``dur`` and ``speed``.
    model, member, settings, info, mc, idx
        Bound by the objective: model, muscle member, constants, scalars, muscle
        parameters (fmax, lceopt, width, FT) and the Lce/a columns.

    Returns
    -------
    jax.Array
        Scalar ``log(CoT)`` or ``CoT ** exponent``.
    """
    fmax, lceopt, width, FT, sin_a0, penn, vmax = mc
    lce_idx, a_idx, e_idx = idx
    n = info["n_nodes"]
    s0, s1 = info["s_slice"]
    c0, c1 = info["c_slice"]

    st = states[:n]
    h = jnp.ravel(globals_.dur)[0] / (n - 1)
    act_states = st.actuator_model[:, s0:s1]
    act = act_states[:, a_idx]

    cur = st[1:n]                                                 # end node of every interval (backward Euler)
    cur = cur.replace(actuator_model=act_states[1:n])
    consts = settings["constants"]
    consts = consts.replace(actuator_model=consts.actuator_model[..., c0:c1])
    if info["rigid_tendon"]:
        # no fibre-length state: length and velocity from q, qd; contractile force = active force (no passive part)
        lce_nodes, lce_dot_nodes = member.get_lce(cur)
        s_end, s_dot = lce_nodes.T, lce_dot_nodes.T               # (intervals, muscles); no pennation
        F_ce = member.muscle_equations(cur, None, consts, model)[0].T
    else:
        lce = act_states[:, lce_idx]
        # The toolbox's muscle state s: contraction length along the tendon.
        s = jnp.where(penn, jnp.sqrt(jnp.maximum(lce**2 - sin_a0**2, 0.0)), lce)
        s_dot = (s[1:] - s[:-1]) / h                              # backward difference, as in the dynamics
        s_end = s[1:]
        cos_p = jnp.where(penn, s_end / lce[1:], 1.0)
        lce_dot = s_dot * cos_p                                   # gait3d.c: Lcedot = sdot * cosp
        F_bio = member.muscle_equations(cur, lce_dot, consts, model)[0].T   # (nodes, muscles)
        # biosym: Fmax (a F1 F2 + 0.001 Lcedot) cos(alpha); the toolbox's forceCE: Fmax (a F1 F2 cos(alpha) + 0.001 sdot)
        F_ce = F_bio + fmax * 1e-3 * (s_dot - lce_dot * cos_p)

    if info["metabolic_model"] == "umberger":
        # post-processing model of the toolbox (not smooth): needs the excitation state and vmax
        edot = metabolics.umberger_rate(
            F_ce, act_states[1:, e_idx], act[1:], s_end, s_dot, fmax, lceopt, FT, width, vmax
        )
    else:
        edot = metabolics.bhargava_act_rate(
            F_ce, act[1:], s_end, s_dot, fmax, lceopt, FT, width, info["epsilon"], lengthening_heat=info["lengthening_heat"],
            epsilon_work=info.get("epsilon_work")
        )
    rate = jnp.sum(jnp.mean(edot, axis=0)) / info["mass"]
    speed = jnp.linalg.norm(jnp.ravel(globals_.speed))
    cot = (rate + 1.0) / speed / info["gravity"]
    if info["exponent"] == "log":
        return jnp.log(cot)
    return cot ** info["exponent"]
