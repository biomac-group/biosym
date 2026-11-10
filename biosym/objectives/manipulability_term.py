import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives.base_objective import BaseObjective


class Objective(BaseObjective):
    """
    Objective term penalising limbs that are close to a kinematic singularity.

    A fully extended limb has every joint on one line with the foot, so
    rotating any joint moves the foot in the same direction: no combination of
    joint motions moves the foot along the limb axis. The foot Jacobian has
    lost rank. Since joint torque relates to foot force by tau = J' f, a force
    along that axis maps to zero joint torque -- the skeleton carries it and no
    muscle is needed.

    A straight limb supports weight for free, so the effort at a whole
    continuum of such poses is indistinguishable from zero, and the solver
    wanders between them. This term is not flat. Yoshikawa's manipulability
    measure

        w = sqrt(det(J J'))

    vanishes at a singularity and is largest for a well-flexed limb, so
    penalising 1/w has a genuine interior minimum.

    The claim it encodes is about capability rather than instantaneous cost: a
    standing model has to be able to modulate the force at its feet, to sway,
    resist a push, or push off. At a singular configuration it cannot generate
    any force along the limb axis at all. Standing on locked
    joints is cheap and leaves you unable to respond.

    The measure is computed from det(J J') rather than from singular values:
    the determinant is a polynomial in the Jacobian entries and differentiates
    cleanly, whereas an SVD has an ill-defined gradient exactly where the
    singular values coincide.

    Parameters
    ----------
    contacts : list of str
        Contact geometry names, one per limb.
        The limb's joint chain is found by walking up the kinematic tree from
        that contact's body.
    roots : list of str, optional
        Body names at which to stop walking up the tree, so trunk and pelvis
        coordinates do not enter a limb's Jacobian. Default
        ["pelvis", "upper_trunk"]. Walking also stops at any body with no
        parent joint, which is what happens e.g., at a welded scapula.
    axes : list of int, optional
        Ground-frame axes the foot can move in. Default [0, 1] (x and y), the
        plane of a sagittal model. Include 2 for a 3D model.
    exponent : float, optional
        Power applied to the reciprocal measure. Default 1. Higher values
        push harder away from singularity but steepen the cost near it.
    eps : float, optional
        Floor on w, as a fraction of L_ref^2, keeping the reciprocal finite at
        an exact singularity. Default 1e-3.
    normalize : bool, optional
        Opt-in, default False. The default cost per limb is (eps / w)^n, which
        is 1 at an exact singularity but ~1e-3..1e-2 for a well-flexed limb, so
        the term is tiny wherever a solution actually lives. With normalize the
        per-limb cost is (w_ref / w)^n, w_ref = L_ref^(n_axes): a limb whose
        manipulability equals the reference area costs 1, a well-flexed limb
        costs O(1..10), a near-singular one costs up to 1/eps_frac. Same
        minimiser as the default (a constant factor eps_frac^-n), but O(1), so
        it needs no obj_scaling_factor and its weight is comparable with other
        normalized terms.
    """

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings

        contact_model = getattr(model, "contact_model", None)
        if contact_model is None:
            raise ValueError("manipulability_term needs a model with a contact model.")

        contrib = []
        for feature, other in contact_model.pairs:
            contrib.append(feature)
            if other.parent_body != "ground_frame":
                contrib.append(other)
        available = [g.name for g in contrib]

        wanted = kwargs.get("contacts")
        if not wanted:
            raise ValueError(
                "manipulability_term needs a 'contacts' list, one contact per "
                f"limb. Available: {available}"
            )
        missing = [c for c in wanted if c not in available]
        if missing:
            raise ValueError(
                f"manipulability_term: unknown contacts {missing}. Available: {available}"
            )

        self.contacts = list(wanted)
        self.rows = jnp.array([available.index(c) for c in wanted], dtype=jnp.int32)
        self.axes = jnp.array(kwargs.get("axes", [0, 1]), dtype=jnp.int32)
        self.exponent = float(kwargs.get("exponent", 1.0))
        roots = set(kwargs.get("roots", ["pelvis", "upper_trunk"]))

        # Joint chain per limb, walking up from the contact's body. Restricting
        # the Jacobian to the limb's own joints is what makes the singularity
        # detectable: with the trunk and pelvis coordinates included the matrix
        # almost never loses rank, however straight the limb is.
        self.limb_cols, self.limb_joints = [], []
        for name in wanted:
            body = contrib[available.index(name)].parent_body
            joints = self._chain_to_root(body, roots)
            if len(joints) < len(self.axes):
                raise ValueError(
                    f"manipulability_term: limb at '{name}' has only {len(joints)} "
                    f"joints ({joints}) for {len(self.axes)} axes; the measure "
                    "needs at least as many joints as axes. Check 'roots'."
                )
            self.limb_joints.append(joints)
            self.limb_cols.append(
                jnp.array([model.coordinates.names.index(f"q_{j}") for j in joints],
                          dtype=jnp.int32)
            )

        # Reference area for the measure. w has units of length^(n_axes) for an
        # n_axes-row Jacobian, so normalising by L_ref to that power makes the
        # term dimensionless and comparable across models of any size.
        L_ref = float(kwargs.get("L_ref", 0.0))
        if L_ref <= 0:
            L_ref = self._glenoacetabular(model)
        self.L_ref = L_ref
        self.w_ref = L_ref ** len(self.axes)
        self.eps = float(kwargs.get("eps", 1e-3)) * self.w_ref
        self.normalize = bool(kwargs.get("normalize", False))
        self._pos_fn = contact_model.pos_fn

    # ------------------------------------------------------------------
    def _chain_to_root(self, body, roots):
        """Joint names from `body` up to the first root, nearest first."""
        child_of = {j["child"]: j for j in self.model.dicts["joints"]}
        chain, seen = [], set()
        while body in child_of and body not in roots and body not in seen:
            seen.add(body)
            joint = child_of[body]
            if joint["parent"] in ("ground_frame", "ground"):
                break
            chain.append(joint["name"])
            body = joint["parent"]
        return chain

    def _glenoacetabular(self, model):
        """Hip-to-shoulder distance at the zero pose, as a length scale.

        Falls back to the largest body offset if those joints are absent, so
        the term still works on a model that is not a quadruped.
        """
        try:
            frames, pos = {}, {"ground_frame": np.zeros(3), "ground": np.zeros(3)}
            for j in model.dicts["joints"]:
                frames[j["name"]] = j
            for _ in range(len(model.dicts["bodies"]) + 2):
                for b in model.dicts["bodies"]:
                    if b["name"] in pos:
                        continue
                    if b["parent"] in pos:
                        pos[b["name"]] = pos[b["parent"]] + np.asarray(
                            b["body_offset"], dtype=float)
            hip = pos["femur_r"]
            shoulder = pos["humerus_r"]
            return float(abs(shoulder[0] - hip[0]))
        except Exception:
            offsets = np.asarray(model.default_constants.offset).reshape(-1, 3)
            return float(np.max(np.abs(offsets).sum(axis=1)))

    # ------------------------------------------------------------------
    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Penalises limbs close to a kinematic singularity.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "rows": self.rows,
            "axes": self.axes,
            "limb_cols": self.limb_cols,
            "limb_joints": self.limb_joints,
            "exponent": self.exponent,
            "w_ref": self.w_ref,
            "eps": self.eps,
            "L_ref": self.L_ref,
            "n_limbs": len(self.contacts),
            # Numerator of the per-limb ratio: eps (default, cost in 0..1 with
            # 1 at a singularity) or w_ref (normalize, cost O(1) for a
            # well-flexed limb).
            "numerator": self.w_ref if self.normalize else self.eps,
        }

    def get_objfun(self):
        """:return: The objective function."""
        fun = partial(objfun, model=self.model, pos_fn=self._pos_fn,
                      settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_gradient(self):
        """:return: The gradient of the objective function."""
        fun = partial(objfun, model=self.model, pos_fn=self._pos_fn,
                      settings=self.settings, info=self._get_info())
        return jax.jit(jax.grad(fun, argnums=[0, 1]))


def _materialise(states, model):
    """Fill the derived fields the optimizer leaves as None.

    pos_fn is lambdified over model._symbols and expects the full model state
    vector, but opt_states drops qdd/tau/ext_forces/ext_torques since they are
    not decision variables. Contact positions depend only on q, so zeros are
    correct here.
    """
    fills = {}
    if states.qdd is None:
        fills["qdd"] = jnp.zeros(model.accs.n)
    if states.tau is None:
        fills["tau"] = jnp.zeros(model.tau.n)
    if states.ext_forces is None:
        fills["ext_forces"] = jnp.zeros(model.ext_forces.n)
    if states.ext_torques is None:
        fills["ext_torques"] = jnp.zeros(model.ext_torques.n)
    return states.replace(**fills) if fills else states


def objfun(states_list, globals_dict, model, pos_fn, settings, info):
    """
    Evaluate the objective function.

    :param states_list: States for every node.
    :param globals_dict: Global variables (unused: the measure is a function of
        pose alone).
    :param model: biosym model object.
    :param pos_fn: The contact model's lambdified per-contribution positions.
    :param settings: Settings for the objective function.
    :param info: Information about the objective function.
    :return: The evaluated value of the objective function.
    """
    s = states_list.states if hasattr(states_list, "states") else states_list
    constants = model.default_constants
    c_flat = constants.filter("model").flatten()
    nnodes = settings["nnodes"]
    rows, axes = info["rows"], info["axes"]

    def node_cost(node_states):
        def feet(q):
            filled = _materialise(node_states.replace(q=q), model)
            pos = jnp.asarray(pos_fn(*filled.filter("model").flatten(), *c_flat))
            return pos[rows][:, axes]                     # (n_limbs, n_axes)

        # (n_limbs, n_axes, nq): how each foot moves per unit of each coordinate
        jac = jax.jacobian(feet)(node_states.q)

        total = 0.0
        for i, cols in enumerate(info["limb_cols"]):
            J = jac[i][:, cols]                           # (n_axes, n_joints)
            gram = J @ J.T
            # w = sqrt(det(J J')) -- zero at a singularity, largest when the
            # limb is well flexed. The determinant differentiates cleanly,
            # unlike an SVD at coincident singular values.
            w = jnp.sqrt(jnp.abs(jnp.linalg.det(gram)) + info["eps"] ** 2)
            # eps floors w, so w_ref/w tops out at 1/eps_frac (1000 by
            # default). With the default numerator eps the term is on 0..1,
            # with 1 at an exact singularity, independent of the eps choice.
            # With normalize the numerator is w_ref: O(1) for a flexed limb.
            total = total + jnp.power(info["numerator"] / w, info["exponent"])
        return total / info["n_limbs"]

    q = jnp.asarray(s.q)
    if q.ndim == 1:
        return node_cost(s)
    # vmap rather than a Python loop over nodes, so compile time does not grow
    # with nnodes (same reasoning as com_height / hip_height / contact_share).
    return jnp.mean(jax.vmap(node_cost)(s[:nnodes]))