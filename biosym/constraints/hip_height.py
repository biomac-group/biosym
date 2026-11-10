import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.constraints.base_constraint import BaseConstraint


class Constraint(BaseConstraint):
    """
    Constraint keeping the height of a body origin (by default the hip joint)
    inside a band [min_height, max_height].

    WHY A BAND
    ----------
    A torque-driven model minimising effort has no preference for the crouched
    posture real small mammals use: it either collapses onto passive supports
    or stands on straight, stilt-like limbs. Hip height is the posture
    information that survives in a trackway (it is estimated from footprint
    size), so constraining it encodes evidence rather than a prescribed pose.
    Inside the band the dynamics and the cost decide everything else.

    Encoded as one-sided margins, (h - min)/L_ref >= 0 and (max - h)/L_ref
    >= 0, with bounds [0, +inf), the same convention as contact_share, so a
    positive constraint weight cannot move the band.

    Stated as a constraint rather than a tracking term because the evidence is
    a range, not a target. A penalty needs a weight, and that weight would
    decide where between effort and the target the posture lands. A band has
    nothing to tune, and its width is the uncertainty of the estimate.

    WHAT IS MEASURED
    ----------------
    The vertical position of the ORIGIN of `body` in the ground frame, from the
    model's forward kinematics (run["FK"]). In an OpenSim-derived model a
    child body's origin sits at the joint connecting it to its parent, so the
    origin of the femur is the hip joint centre. In a sagittal model both
    femurs share that point, so femur_r alone is enough. Use humerus_r for
    shoulder height.

    Body order is taken to match model.rigid_bodies, the same assumption as
    com_height (it is the order run["FK"] returns).

    MODES
    -----
    "node" : one row per node; the height must be inside the band at every
             node. Prescribes the whole trajectory, so the band must also
             cover the natural rise and fall of the hip within a stride.
    "mean" : one row; the mean height over the nodes must be inside the band.
             Matches what a trackway gives (a typical value, not a
             trajectory) and leaves the within-stride motion free.
    Use two entries in the setup file to combine them, e.g. a tight "mean"
    band from the evidence plus a loose "node" band against wild bobbing.

    Parameters
    ----------
    mode : {"mean", "node"}, optional
        Default "mean".
    min_height, max_height : float, optional
        Band limits in METRES (a trackway estimate is a length, not a model
        fraction). At least one must be given; a missing one is unbounded.
    body : str, optional
        Body whose origin is measured. Default "femur_r" (hip joint).
    axis : int, optional
        Vertical axis in the ground frame. Default 1 (y up).
    L_ref : float, optional
        Length scaling the residual so rows are O(1) under IPOPT's scaling.
        Default: the midpoint of the band, or the one bound given. It only
        scales the rows; it does not change which poses are feasible.
    """

    def __init__(self, model, settings, args):
        self.model = model
        self.settings = settings.copy()
        self.args = args or {}

        if not hasattr(model, "run") or "FK" not in model.run:
            raise ValueError("hip_height needs a model exposing run['FK'].")

        self.mode = str(self.args.get("mode", "mean")).lower()
        if self.mode not in ("mean", "node"):
            raise ValueError(
                f"hip_height: unknown mode '{self.mode}'. Valid options: "
                "'mean' (one row, mean over nodes), 'node' (one row per node).")

        lo = self.args.get("min_height")
        hi = self.args.get("max_height")
        if lo is None and hi is None:
            raise ValueError(
                "hip_height needs 'min_height' and/or 'max_height' (metres).")
        if lo is not None and hi is not None and float(lo) > float(hi):
            raise ValueError("hip_height: min_height is above max_height.")
        self.min_height = None if lo is None else float(lo)
        self.max_height = None if hi is None else float(hi)

        L_ref = self.args.get("L_ref")
        if L_ref is None:
            given = [v for v in (self.min_height, self.max_height) if v is not None]
            L_ref = float(np.mean(given))
        self.L_ref = float(L_ref)
        if self.L_ref <= 0:
            raise ValueError("hip_height: L_ref must be positive; set it explicitly.")

        self.axis = int(self.args.get("axis", 1))
        self.body = str(self.args.get("body", "femur_r"))
        self.body_idx = _body_index(model, self.body)

        self.nnodes = int(self.settings.get("nnodes"))
        self.nq = int(model.coordinates.n)
        self.nvpn = model.opt_states.size()

        # Which sides exist: rows are [lower margins..., upper margins...].
        self.sides = [s for s, v in (("lower", self.min_height),
                                     ("upper", self.max_height)) if v is not None]
        self.n_per_side = self.nnodes if self.mode == "node" else 1

        # Sparsity, fixed at construction. A node's height depends only on
        # that node's q, which occupies the first nq columns of its block
        # (blocks laid out q, qd, gc_model, actuator_model; column =
        # node * nvpn + index_within_node, as in com_height/contact_share).
        node_cols = (np.arange(self.nnodes)[:, None] * self.nvpn
                     + np.arange(self.nq)[None, :]).reshape(-1)  # (nnodes*nq,)
        if self.mode == "node":
            side_rows = np.repeat(np.arange(self.nnodes), self.nq)
        else:
            side_rows = np.zeros(self.nnodes * self.nq, dtype=int)
        rows, cols = [], []
        for i, _ in enumerate(self.sides):
            rows.append(side_rows + i * self.n_per_side)
            cols.append(node_cols)
        self._rows = jnp.asarray(np.concatenate(rows), dtype=int)
        self._cols = jnp.asarray(np.concatenate(cols), dtype=int)

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Keeps a body origin's height inside a band.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "mode": self.mode,
            "axis": self.axis,
            "body": self.body,
            "body_idx": self.body_idx,
            "L_ref": self.L_ref,
            "nnodes": self.nnodes,
            "sides": tuple(self.sides),
            "min_height": self.min_height,
            "max_height": self.max_height,
            "ncons": self.get_n_constraints(),
            "nnz": self.get_nnz(),
        }

    def get_confun(self):
        """:return: The constraint function."""
        fun = partial(confun, model=self.model,
                      settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_jacobian(self):
        """:return: The Jacobian of the constraint function."""
        fun = partial(jacobian, model=self.model, settings=self.settings,
                      info=self._get_info(), rows=self._rows, cols=self._cols)
        return jax.jit(fun)

    def get_n_constraints(self):
        """Per given bound: one row per node ("node") or one row ("mean")."""
        return len(self.sides) * self.n_per_side

    def get_nnz(self):
        """Exact sparsity: per side, each node contributes its nq columns."""
        return len(self.sides) * self.nnodes * self.nq

    def get_bounds(self):
        """One-sided margins >= 0. 2e19 is IPOPT's infinity."""
        n = self.get_n_constraints()
        return np.zeros(n), np.full(n, 2e19)


def _body_index(model, name):
    """Position of `name` in the FK output (model.rigid_bodies order)."""
    bodies = getattr(model, "rigid_bodies", None)
    if bodies is None:
        raise ValueError("hip_height: model has no rigid_bodies list.")
    names = [b if isinstance(b, str) else getattr(b, "name", str(b))
             for b in bodies]
    if name not in names:
        raise ValueError(f"hip_height: unknown body '{name}'. Available: {names}")
    n_mass = np.asarray(model.default_constants.mass).size
    if n_mass != len(names):
        raise ValueError(
            f"hip_height: rigid_bodies has {len(names)} entries but the model "
            f"has {n_mass} masses, so the FK body order cannot be trusted.")
    return names.index(name)


def _materialise(states, model):
    """Fill the derived fields the optimizer leaves as None (see com_height).
    Body positions depend only on q, so zeros are correct here."""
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


def _node_height(node_states, model, info):
    """Height of the body origin at one node, in metres (scalar)."""
    pos = jnp.asarray(model.run["FK"](_materialise(node_states, model),
                                      model.default_constants)).reshape(-1, 3)
    return pos[info["body_idx"], info["axis"]]


def _node_states(states_list, info):
    """States of the first nnodes nodes, always with a leading node axis."""
    s = states_list.states if hasattr(states_list, "states") else states_list
    if jnp.asarray(s.q).ndim == 1:
        return jax.tree_util.tree_map(lambda x: x[None], s)
    return s[: info["nnodes"]]


def hip_heights(states_list, model, settings, info):
    """Height of the measured body origin at every node, metres. Shape (n,).
    vmap rather than a Python loop, so compile time does not grow with nnodes
    (same reasoning as com_height)."""
    s = _node_states(states_list, info)
    return jax.vmap(lambda ns: _node_height(ns, model, info))(s)


def confun(states_list, globals_dict, model, settings, info):
    """
    Margins, non-negative when the band is met: (h - min)/L_ref for the lower
    side and (max - h)/L_ref for the upper side, per node ("node") or for the
    mean over nodes ("mean"). Rows: all lower margins, then all upper.

    :param globals_dict: unused, height depends on pose alone.
    """
    h = hip_heights(states_list, model, settings, info)
    if info["mode"] == "mean":
        h = jnp.mean(h)[None]
    out = []
    if "lower" in info["sides"]:
        out.append((h - info["min_height"]) / info["L_ref"])
    if "upper" in info["sides"]:
        out.append((info["max_height"] - h) / info["L_ref"])
    return jnp.concatenate(out)


def jacobian(states_list, globals_dict, model, settings, info, rows, cols):
    """
    Sparse (rows, cols, data) Jacobian, exact sparsity: only q of each node
    enters. Per node, d(height)/dq by autodiff of the FK, then scaled by
    1/L_ref ("node") or 1/(L_ref * nnodes) ("mean").
    """
    s = _node_states(states_list, info)

    def dh_dq(ns):
        return jax.grad(lambda q: _node_height(ns.replace(q=q), model, info))(ns.q)

    g = jax.vmap(dh_dq)(s) / info["L_ref"]                     # (nnodes, nq)
    if info["mode"] == "mean":
        g = g / g.shape[0]
    g = g.reshape(-1)
    # Lower margin rises with h (+g), upper margin falls with it (-g).
    data = [g if side == "lower" else -g for side in info["sides"]]
    return rows, cols, jnp.concatenate(data)