import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.constraints.base_constraint import BaseConstraint


class Constraint(BaseConstraint):
    """
    Constraint on the forward distance between pairs of points: a front point
    (forefoot, shoulder) must stay at least `min_spacing` ahead of a back point
    (hindfoot, hip), and optionally at most `max_spacing` ahead.

    WHAT THIS IS FOR
    ----------------
    With a mobile spine and generous joint ranges, a quadruped model can fold
    its trunk until the forelimbs stand behind the hindlimbs. Nothing in the
    dynamics forbids it, and an effort-only cost often prefers it. A trackway
    records the manus ahead of the pes, so "forefoot ahead of hindfoot" is
    evidence, not an imposed pose, in the same way hip height is. Inside the
    allowed spacing everything else is left to the dynamics and the cost.

    WALKING
    -------
    In a walk or trot the ipsilateral forefoot stays ahead of the hindfoot at
    every instant: the hindfoot swings forward towards the forefoot's last
    print, but by then the forefoot is already ahead. The closest approach is
    roughly glenoacetabular distance minus half a stride, comfortably positive
    in a walk. So min_spacing = 0 in "node" mode is a pure ordering statement
    that does not restrict a walk. It is not valid for gallops or bounds, where
    the hindfeet land ahead of the forefeet.

    Points are measured whether the foot is loaded or in swing; ordering is a
    property of the body, not of the contact state.

    MODES
    -----
    "node" : one row per pair and node; the spacing holds at every instant.
    "mean" : one row per pair; the spacing averaged over the nodes is bounded.
             Use this with a trackway manus-pes distance, which is a typical
             value rather than a trajectory.

    Encoded as one-sided margins, (d - min)/L_ref >= 0 and (max - d)/L_ref >= 0,
    bounds [0, +inf), the same convention as contact_share and hip_height, so a
    positive constraint weight cannot move the band.

    Parameters
    ----------
    pairs : list of [front, back]
        Each entry names a contact geometry (as in contact_share) or a body
        (its origin, from run["FK"]). Default: right and left foretoes ahead of
        the same-side hindtoes,
        [[foretoes_r_contact, hindtoes_r_contact],
         [foretoes_l_contact, hindtoes_l_contact]].
        Use [humerus_r, femur_r] to order the shoulder ahead of the hip.
    mode : {"node", "mean"}, optional
        Default "node".
    min_spacing, max_spacing : float, optional
        Bounds on front_x - back_x in METRES (forward positive). At least one
        is required; a missing one is unbounded. min_spacing = 0 orders the
        points without fixing a distance.
    forward : {1, -1}, optional
        Sign of the forward direction along `axis`. Default 1 (+x forward).
    axis : int, optional
        Horizontal axis in the ground frame. Default 0 (x).
    L_ref : float, optional
        Length scaling the residual so rows are O(1). Only scales the rows; it
        does not change which poses are feasible. Default: the
        glenoacetabular distance (hip to shoulder at the zero pose).
    """

    def __init__(self, model, settings, args):
        self.model = model
        self.settings = settings.copy()
        self.args = args or {}

        self.mode = str(self.args.get("mode", "node")).lower()
        if self.mode not in ("node", "mean"):
            raise ValueError(
                f"horizontal_spacing: unknown mode '{self.mode}'. Valid "
                "options: 'node' (every node), 'mean' (mean over nodes).")

        lo, hi = self.args.get("min_spacing"), self.args.get("max_spacing")
        if lo is None and hi is None:
            raise ValueError(
                "horizontal_spacing needs 'min_spacing' and/or 'max_spacing' "
                "(metres, forward positive).")
        if lo is not None and hi is not None and float(lo) > float(hi):
            raise ValueError("horizontal_spacing: min_spacing is above max_spacing.")
        self.min_spacing = None if lo is None else float(lo)
        self.max_spacing = None if hi is None else float(hi)
        self.sides = [s for s, v in (("lower", self.min_spacing),
                                     ("upper", self.max_spacing)) if v is not None]

        self.axis = int(self.args.get("axis", 0))
        self.forward = float(self.args.get("forward", 1))
        if self.forward not in (1.0, -1.0):
            raise ValueError("horizontal_spacing: forward must be 1 or -1.")

        # ---- resolve point names to contact rows or FK body rows
        contacts = _contact_names(model)
        bodies = _body_names(model)
        pairs = self.args.get("pairs") or [
            ["foretoes_r_contact", "hindtoes_r_contact"],
            ["foretoes_l_contact", "hindtoes_l_contact"]]
        self.pairs = [list(p) for p in pairs]
        kinds, idxs = [], []
        for pair in self.pairs:
            if len(pair) != 2:
                raise ValueError(
                    f"horizontal_spacing: each pair needs [front, back]; got {pair}.")
            for name in pair:
                if name in contacts:
                    kinds.append(0)
                    idxs.append(contacts.index(name))
                elif name in bodies:
                    kinds.append(1)
                    idxs.append(bodies.index(name))
                else:
                    raise ValueError(
                        f"horizontal_spacing: '{name}' is neither a contact "
                        f"({contacts}) nor a body ({bodies}).")
        self.kinds = tuple(kinds)          # static: 0 contact, 1 body
        self.idxs = tuple(idxs)
        self.use_contacts = 0 in kinds
        self.use_bodies = 1 in kinds
        if self.use_contacts:
            self._pos_fn = model.contact_model.pos_fn
        else:
            self._pos_fn = None
        if self.use_bodies and (not hasattr(model, "run") or "FK" not in model.run):
            raise ValueError("horizontal_spacing: body points need run['FK'].")

        L_ref = self.args.get("L_ref")
        if L_ref is None:
            L_ref = _glenoacetabular(model)
        self.L_ref = float(L_ref)
        if self.L_ref <= 0:
            raise ValueError("horizontal_spacing: L_ref must be positive.")

        self.nnodes = int(self.settings.get("nnodes"))
        self.nq = int(model.coordinates.n)
        self.nvpn = model.opt_states.size()
        self.npairs = len(self.pairs)
        self.n_per_side = self.npairs * (self.nnodes if self.mode == "node" else 1)

        # ---- sparsity, fixed at construction. Data are flattened in the
        # order side, pair, node, q-index; rows and cols follow that order.
        rows, cols = [], []
        for si, _ in enumerate(self.sides):
            for p in range(self.npairs):
                for k in range(self.nnodes):
                    r = (si * self.n_per_side
                         + (p * self.nnodes + k if self.mode == "node" else p))
                    rows.append(np.full(self.nq, r))
                    cols.append(k * self.nvpn + np.arange(self.nq))
        self._rows = jnp.asarray(np.concatenate(rows), dtype=int)
        self._cols = jnp.asarray(np.concatenate(cols), dtype=int)

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Bounds the forward spacing of point pairs.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "mode": self.mode,
            "sides": tuple(self.sides),
            "min_spacing": self.min_spacing,
            "max_spacing": self.max_spacing,
            "axis": self.axis,
            "forward": self.forward,
            "kinds": self.kinds,
            "idxs": self.idxs,
            "use_contacts": self.use_contacts,
            "use_bodies": self.use_bodies,
            "L_ref": self.L_ref,
            "nnodes": self.nnodes,
            "npairs": self.npairs,
            "ncons": self.get_n_constraints(),
            "nnz": self.get_nnz(),
        }

    def get_confun(self):
        """:return: The constraint function."""
        fun = partial(confun, model=self.model, pos_fn=self._pos_fn,
                      settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_jacobian(self):
        """:return: The Jacobian of the constraint function."""
        fun = partial(jacobian, model=self.model, pos_fn=self._pos_fn,
                      settings=self.settings, info=self._get_info(),
                      rows=self._rows, cols=self._cols)
        return jax.jit(fun)

    def get_n_constraints(self):
        """Per given bound: one row per pair per node ("node") or per pair."""
        return len(self.sides) * self.n_per_side

    def get_nnz(self):
        """Exact sparsity: each node's spacing depends only on its own q."""
        return len(self.sides) * self.npairs * self.nnodes * self.nq

    def get_bounds(self):
        """One-sided margins >= 0. 2e19 is IPOPT's infinity."""
        n = self.get_n_constraints()
        return np.zeros(n), np.full(n, 2e19)


# ----------------------------------------------------------------------
def _contact_names(model):
    """Contact contribution names in pos_fn row order (as contact_share)."""
    cm = getattr(model, "contact_model", None)
    if cm is None:
        return []
    names = []
    for feature, other in cm.pairs:
        names.append(feature.name)
        if other.parent_body != "ground_frame":
            names.append(other.name)
    return names


def _body_names(model):
    """Body names in run["FK"] order (model.rigid_bodies, as com_height)."""
    bodies = getattr(model, "rigid_bodies", None) or []
    return [b if isinstance(b, str) else getattr(b, "name", str(b)) for b in bodies]


def _glenoacetabular(model):
    """Hip-to-shoulder distance at the zero pose, as a length scale.

    Same definition as manipulability_term._glenoacetabular, so every term in
    the toolbox normalises by the same length: the horizontal distance between
    the femur_r and humerus_r origins (hip and shoulder joints), from summed
    body offsets at the zero pose. Falls back to the largest body offset if
    those bodies are absent, so non-quadruped models still work.
    """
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


def _materialise(states, model):
    """Fill the derived fields the optimizer leaves as None (see com_height).
    Positions depend only on q, so zeros are correct here."""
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


def _node_spacing(node_states, model, pos_fn, info):
    """front_x - back_x for every pair at one node, forward positive. (npairs,)"""
    filled = _materialise(node_states, model)
    P = B = None
    if info["use_contacts"]:
        c_flat = model.default_constants.filter("model").flatten()
        P = jnp.asarray(pos_fn(*filled.filter("model").flatten(), *c_flat)).reshape(-1, 3)
    if info["use_bodies"]:
        B = jnp.asarray(model.run["FK"](filled, model.default_constants)).reshape(-1, 3)
    xs = [(P if kind == 0 else B)[i, info["axis"]]
          for kind, i in zip(info["kinds"], info["idxs"])]
    xs = jnp.stack(xs).reshape(-1, 2)            # (npairs, [front, back])
    return info["forward"] * (xs[:, 0] - xs[:, 1])


def _node_states(states_list, info):
    """First nnodes nodes, always with a leading node axis."""
    s = states_list.states if hasattr(states_list, "states") else states_list
    if jnp.asarray(s.q).ndim == 1:
        return jax.tree_util.tree_map(lambda x: x[None], s)
    return s[: info["nnodes"]]


def spacings(states_list, model, pos_fn, settings, info):
    """Spacing per node and pair, metres. Shape (nnodes, npairs)."""
    s = _node_states(states_list, info)
    return jax.vmap(lambda ns: _node_spacing(ns, model, pos_fn, info))(s)


def confun(states_list, globals_dict, model, pos_fn, settings, info):
    """
    Margins, non-negative when met. Rows: side (lower, upper), then pair,
    then node ("node" mode) -- matching the Jacobian's row order.

    :param globals_dict: unused, spacing depends on pose alone.
    """
    d = spacings(states_list, model, pos_fn, settings, info)    # (n, npairs)
    d = d.T                                                      # (npairs, n)
    if info["mode"] == "mean":
        d = jnp.mean(d, axis=1, keepdims=True)                   # (npairs, 1)
    out = []
    if "lower" in info["sides"]:
        out.append(((d - info["min_spacing"]) / info["L_ref"]).reshape(-1))
    if "upper" in info["sides"]:
        out.append(((info["max_spacing"] - d) / info["L_ref"]).reshape(-1))
    return jnp.concatenate(out)


def jacobian(states_list, globals_dict, model, pos_fn, settings, info, rows, cols):
    """
    Sparse (rows, cols, data), exact sparsity: only each node's own q enters.
    Data order: side, pair, node, q-index (as rows/cols built in __init__).
    """
    s = _node_states(states_list, info)

    def dd_dq(ns):
        return jax.jacobian(
            lambda q: _node_spacing(ns.replace(q=q), model, pos_fn, info))(ns.q)

    g = jax.vmap(dd_dq)(s) / info["L_ref"]          # (n, npairs, nq)
    g = jnp.transpose(g, (1, 0, 2))                 # (npairs, n, nq)
    if info["mode"] == "mean":
        g = g / g.shape[1]
    g = g.reshape(-1)
    data = [g if side == "lower" else -g for side in info["sides"]]
    return rows, cols, jnp.concatenate(data)