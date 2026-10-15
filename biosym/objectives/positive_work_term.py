import os
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives.base_objective import BaseObjective


class Objective(BaseObjective):
    """
    Mechanical cost of transport from the actuators' positive work.

    WHY
    ---
    effort_term charges each actuator's activation (|u|^p, u relative to its
    own strength). It never charges mechanical work, so a solution can waste
    energy freely as long as no weak actuator works hard -- e.g. dragging a
    stiff, loaded forefoot along the ground while the strong hindlimb pushes
    against the friction. Every joule lost to sliding, collisions or damping
    has to be supplied as positive actuator work, so charging that work makes
    such solutions expensive without any rule about slipping.

    Work-based costs are the standard assumption for predicting gait from
    first principles: Srinivasan & Ruina 2006 (Nature 439:72-75, positive
    work, minimal biped); Polet & Bertram 2019 (PLoS Comput Biol
    15:e1007444, work + force-rate, quadruped); Polet & Bertram 2022 (Front
    Bioeng Biotechnol 10:826336, limb work, quadruped); Polet & Hutchinson
    2022 (Front Bioeng Biotechnol 9:800311, archosaur vs fossil trackways);
    Xi, Yesilevskiy & Remy 2016 (Int J Robot Res 35:1140-1154, cost of
    transport, quadruped).

    WHAT IT COMPUTES
    ----------------
        P_a,k = tau_a,k * qd_j(a),k                 joint power of actuator a
        W+    = sum_k sum_a  pos(P_a,k) * h         h = dur / (nnodes_dur - 1)
        W-    = sum_k sum_a  pos(-P_a,k) * h
        J     = (W+ + negative_weight * W-) / (m g d)      d = speed * dur

    i.e. a dimensionless mechanical cost of transport (CoT+), the same number
    the results report prints as cost_of_transport_positive. Each
    backward-Euler interval k-1 -> k is evaluated at node k, so the sum must
    cover exactly the nodes that close an interval:

      * periodic grid (nnodes_dur = nnodes + 1): the window has nnodes
        intervals; the last one ends at the implicit node N, the periodic
        (mirrored) copy of node 0, whose power equals node 0's (summed over
        actuators). All nodes 0..N-1 are summed.
      * open grid (nnodes_dur = nnodes): nodes 1..N-1.

    Leaving node 0 out of a periodic grid makes it a free node: the solver
    moves all positive work into it (seen as joint velocities at their bounds
    and a ground-force spike at node 0). For a half-stride problem the window
    is half a stride and d is the distance travelled in it, so J is the CoT of
    the full stride.

    Only actuator torque counts. Passive torques (damping, springs, range
    walls) are free, as in effort_term: elastic energy is returned and
    damping costs no metabolic energy.

    pos(x) is smoothed, 0.5 * (x + sqrt(x^2 + eps^2)), so the term is
    differentiable at zero power. eps is a power (W); the default scales with
    the animal (see eps_rel).

    Torques come from the model's own actuator forward(), so the term works
    for CoordinateActuator (u * optimal_force) and TorqueActuator alike.
    Muscle-driven models are not supported (their joint power is not
    tau_actuator * qd of a single state).

    A single-node (static) problem has no motion; the term returns 0.

    Parameters
    ----------
    negative_weight : float, default 0.0
        Weight of negative work relative to positive work. 0 gives pure
        positive work (CoT+). A metabolic-style cost uses the efficiencies of
        Margaria 1968 (Int Z angew Physiol 25:339-351): positive work at 25 %
        and negative at -120 % efficiency, i.e. relative weight 0.25/1.2 ~ 0.21.
    eps_rel : float, default 1e-4
        Smoothing width as a fraction of the dynamic-similarity power scale
        m * g * sqrt(g * L_ref), L_ref = glenoacetabular distance (as in
        acceleration_term). For the 34 g mouse that scale is ~0.25 W, so
        eps ~ 2.5e-5 W, small next to typical joint powers (~1e-3 W).
    eps : float, optional
        Absolute smoothing width in W; overrides eps_rel.
    actuators : list of str, optional
        Actuator names (as in the .osim) to include. Default: all. Pinned
        joints contribute nothing anyway (qd = 0).
    """

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings

        self.negative_weight = float(kwargs.get("negative_weight", 0.0))
        if self.negative_weight < 0:
            raise ValueError("positive_work_term: negative_weight must be >= 0.")

        consts = model.default_constants
        self.g = float(np.abs(np.asarray(consts.g)).max())
        self.mass = float(np.sum(np.asarray(consts.mass)))
        if self.g <= 0 or self.mass <= 0:
            raise ValueError("positive_work_term: need positive mass and gravity.")

        L_ref = kwargs.get("L_ref")
        if L_ref is None:
            L_ref = _glenoacetabular(model)
        self.L_ref = float(L_ref)

        if kwargs.get("eps") is not None:
            self.eps = float(kwargs["eps"])
        else:
            p_scale = self.mass * self.g * np.sqrt(self.g * self.L_ref)
            self.eps = float(kwargs.get("eps_rel", 1e-4)) * p_scale
        if self.eps <= 0:
            raise ValueError("positive_work_term: eps must be positive.")

        # Actuator -> joint torque map, taken from the actuator model itself.
        # forward() maps (n, n_act) controls to (n, n_dof) joint torques and is
        # linear in the controls for torque actuators, so it is evaluated
        # inside the jitted objective (Python loops there unroll at trace time).
        acts = model.actuators
        n_act = acts.get_n_actuators()
        self.n_dof = int(model.coordinates.n)
        names = list(getattr(acts, "actuators", {}).keys())

        mask = np.ones(n_act)
        wanted = kwargs.get("actuators")
        if wanted:
            missing = [a for a in wanted if a not in names]
            if missing:
                raise ValueError(f"positive_work_term: unknown actuators {missing}. "
                                 f"Available: {names}")
            mask = np.array([1.0 if a in wanted else 0.0 for a in names])
        self.act_mask = jnp.asarray(mask)

        def torques(u):
            return acts.forward(SimpleNamespace(actuator_model=u), None, model)
        self._torques = torques

        # Fail here, with a clear message, rather than inside the solver.
        try:
            test = np.asarray(torques(jnp.zeros((2, n_act))))
        except Exception as exc:
            raise NotImplementedError(
                f"positive_work_term: could not evaluate joint torques from "
                f"'{type(acts).__name__}'.forward(). The term supports torque "
                f"actuators (CoordinateActuator, TorqueActuator)."
            ) from exc
        if test.shape != (2, self.n_dof):
            raise NotImplementedError(
                f"positive_work_term: '{type(acts).__name__}'.forward() returned "
                f"shape {test.shape}, expected (n, {self.n_dof}).")

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Mechanical cost of transport (actuator positive work).",
            "required_variables": None,
            "torques": self._torques,
            "act_mask": self.act_mask,
            "negative_weight": self.negative_weight,
            "eps": self.eps,
            "mass": self.mass,
            "g": self.g,
        }

    def get_objfun(self):
        """:return: The objective function."""
        fun = partial(objfun, settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_gradient(self):
        """:return: The gradient of the objective function."""
        fun = partial(objfun, settings=self.settings, info=self._get_info())
        return jax.jit(jax.grad(fun, argnums=[0, 1]))


def _glenoacetabular(model):
    """Hip-to-shoulder distance at the zero pose (same as acceleration_term)."""
    try:
        pos = {"ground_frame": np.zeros(3), "ground": np.zeros(3)}
        bodies = model.dicts["bodies"]
        for _ in range(len(bodies) + 2):
            for b in bodies:
                if b["name"] in pos:
                    continue
                if b["parent"] in pos:
                    pos[b["name"]] = pos[b["parent"]] + np.asarray(
                        b["body_offset"], dtype=float)
        L = float(abs(pos["humerus_r"][0] - pos["femur_r"][0]))
        if L > 0:
            return L
    except Exception:
        pass
    offsets = np.asarray(model.default_constants.offset).reshape(-1, 3)
    return float(np.max(np.abs(offsets).sum(axis=1)))


def _smooth_pos(x, eps):
    return 0.5 * (x + jnp.sqrt(x * x + eps * eps))


def joint_power(states_list, settings, info):
    """Actuator joint power per node, (nnodes, n_dof), in W."""
    nnodes = settings["nnodes"]
    u = jnp.asarray(states_list.actuator_model)[:nnodes] * info["act_mask"][None, :]
    tau = info["torques"](u)                                  # (nnodes, n_dof)
    qd = jnp.asarray(states_list.qd)[:nnodes]
    return tau * qd


def objfun(states_list, globals_dict, settings, info):
    """
    Evaluate the objective function.

    :param states_list: States for every node (needs actuator_model and qd).
    :param globals_dict: Global variables; dur and speed give h and distance.
    :param settings: Settings for the objective function.
    :param info: Information about the objective function.
    :return: Dimensionless mechanical cost of transport.
    """
    nnodes = settings["nnodes"]
    if nnodes < 2 or globals_dict is None:
        return jnp.asarray(0.0)
    nnodes_dur = int(settings.get("nnodes_dur", nnodes))

    dur = globals_dict.dur
    speed = globals_dict.speed
    h = dur / (nnodes_dur - 1)                                # the dynamics' step

    P = joint_power(states_list, settings, info)
    if nnodes_dur <= nnodes:                                  # open grid
        P = P[1:]
    eps = info["eps"]
    work = jnp.sum(_smooth_pos(P, eps))
    if info["negative_weight"] > 0:
        work = work + info["negative_weight"] * jnp.sum(_smooth_pos(-P, eps))
    work = work * h

    distance = speed * dur
    return work / (info["mass"] * info["g"] * distance)