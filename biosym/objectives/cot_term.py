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


class Objective(BaseObjective):
    """
    Cost of transport from the smooth Bhargava model (``bhargavaact``).

    ``CoT = ((mean_t sum_m Edot_m) / m + 1 W/kg) / (speed * g)``, the objective
    being ``log(CoT)`` (``exponent: log``) or ``CoT ** exponent``. The +1 W/kg is
    the basal rate of the BioMAC toolbox. Fibre velocity is the forward
    difference of the normalised fibre length between nodes, as in the toolbox.

    Inputs follow ``getMetabolicRate_pernode`` of the toolbox, not biosym's native
    muscle variables: the toolbox passes the contractile-element length *along the
    tendon* ``s`` (``Lce = sqrt(s^2 + sin(alpha0)^2)``, ``s = Lce`` for
    ``alpha0 < 0.01``) and its forward difference ``sdot``, and the
    contractile-element force ``Fmax (a F1 F2 cos(alpha) + 0.001 sdot)``. A periodic
    problem is evaluated over all ``nnodes_dur - 1`` intervals, the last one ending
    on the wrap node, with ``h = dur / (nnodes_dur - 1)``.

    Needs a periodic problem with a ``speed`` global and a Thelen2003 muscle
    model (the contractile-element force-length width is read from it).

    Parameters
    ----------
    epsilon : float, optional
        Smoothing of the max/min operators in the model. Default 1e-3.
    exponent : float or "log", optional
        Default "log".
    """

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings
        # All node blocks of the problem; one more than nnodes when periodic (the wrap node).
        self.n_nodes = int(settings.get("nnodes_dur", settings["nnodes"]))
        self.epsilon = float(kwargs.get("epsilon", 1e-3))
        exponent = kwargs.get("exponent", "log")
        self.exponent = exponent if exponent == "log" else float(exponent)

        member, s0, c0 = _find_muscle_member(model)
        if "gamma" not in member.muscle_constants:
            raise ValueError("cot_term supports the Thelen2003 muscle model only.")
        self.member = member
        self.s_slice = (s0, s0 + member.get_n_states())
        self.c_slice = (c0, c0 + member.get_n_constants())
        mc = member.muscle_constants
        self.fmax = jnp.asarray(mc["fmax"]).reshape(-1)
        self.lceopt = jnp.asarray(mc["lceopt"]).reshape(-1)
        self.width = jnp.sqrt(jnp.asarray(mc["gamma"]).reshape(-1))
        self.FT = jnp.asarray(metabolics.fast_twitch_fractions(member.names), dtype=float)
        alpha0 = jnp.asarray(mc["alpha0"]).reshape(-1)
        self.sin_a0 = jnp.sin(alpha0)
        self.penn = alpha0 >= 0.01          # the toolbox treats smaller angles as unpennated
        self.lce_idx = np.asarray(member.idx["Lce"])
        self.a_idx = np.asarray(member.idx["a"])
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
            "exponent": self.exponent,
        }

    def _bound(self):
        return partial(objfun, model=self.model, settings=self.obj_settings, info=self._get_info(),
                       member=self.member, mc=(self.fmax, self.lceopt, self.width, self.FT, self.sin_a0, self.penn),
                       idx=(self.lce_idx, self.a_idx))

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
    fmax, lceopt, width, FT, sin_a0, penn = mc
    lce_idx, a_idx = idx
    n = info["n_nodes"]
    s0, s1 = info["s_slice"]
    c0, c1 = info["c_slice"]

    st = states[:n]
    h = jnp.ravel(globals_.dur)[0] / (n - 1)
    act_states = st.actuator_model[:, s0:s1]
    lce = act_states[:, lce_idx]
    act = act_states[:, a_idx]

    # The toolbox's muscle state s: contraction length along the tendon.
    s = jnp.where(penn, jnp.sqrt(jnp.maximum(lce**2 - sin_a0**2, 0.0)), lce)
    s_dot = (s[1:] - s[:-1]) / h                                  # forward difference, as statesd
    cos_p = jnp.where(penn, s[:-1] / lce[:-1], 1.0)
    lce_dot = s_dot * cos_p                                       # gait3d.c: Lcedot = sdot * cosp

    cur = st[:n - 1]
    cur = cur.replace(actuator_model=act_states[:n - 1])
    consts = settings["constants"]
    consts = consts.replace(actuator_model=consts.actuator_model[..., c0:c1])
    F_bio = member.muscle_equations(cur, lce_dot, consts, model)[0].T   # (nodes, muscles)
    # biosym: Fmax (a F1 F2 + 0.001 Lcedot) cos(alpha); the toolbox's forceCE: Fmax (a F1 F2 cos(alpha) + 0.001 sdot)
    F_ce = F_bio + fmax * 1e-3 * (s_dot - lce_dot * cos_p)

    edot = metabolics.bhargava_act_rate(
        F_ce, act[:-1], s[:-1], s_dot, fmax, lceopt, FT, width, info["epsilon"]
    )
    rate = jnp.sum(jnp.mean(edot, axis=0)) / info["mass"]
    speed = jnp.linalg.norm(jnp.ravel(globals_.speed))
    cot = (rate + 1.0) / speed / info["gravity"]
    if info["exponent"] == "log":
        return jnp.log(cot)
    return cot ** info["exponent"]
