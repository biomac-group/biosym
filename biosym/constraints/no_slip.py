import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.constraints.base_constraint import BaseConstraint


class Constraint(BaseConstraint):
    """
    Constraint forbidding loaded contacts from sliding.

    ----------------
    Nothing in a predictive problem charges for slip: friction dissipates
    energy, but that is not actuator effort or work, so a gait in which a foot
    skates along the ground at the friction limit can be the cheapest one.
    Real stance feet stick, and for animals known only from trackways this is
    evidence rather than assumption: a clear print means the foot did not skid
    while it carried load.

    The friction law alone cannot express this. Its coefficients bound the
    force ratio |F_t|/F_n, they do not forbid slip, and raising them changes
    the physics (the foot may then push sideways harder) instead of stating
    the behaviour. This constraint leaves the contact physics untouched and
    removes the sliding solutions from the feasible set.

    WHAT IS MEASURED
    ----------------
    Per contact and node, the load-weighted slip

        s = (F_n+ / W) * (slip / v_ref)

    F_n+   normal contact force (smooth positive part), N
    W      body weight, N
    slip   tangential velocity of the contact relative to the other surface,
           the same quantity the friction law uses (smoothed norm), m/s
    v_ref  reference speed, m/s

    Requiring s <= eps gates the slip by the load: a contact that carries
    nothing (swing, light touch) may move freely, a loaded one may not.
    Physically F_n * slip is, up to the friction coefficient, the power the
    contact dissipates by sliding, so eps bounds the frictional dissipation
    of each contact relative to W * v_ref. It reads directly as a slip limit:

        allowed slip = eps * v_ref / (load fraction of body weight)

    e.g. eps = 0.02, v_ref = walking speed: a contact carrying 50 % BW may
    slip at most 4 % of the walking speed, one carrying 100 % BW at most 2 %.

    Being a product, the measure needs nothing from the friction law (no mu,
    no cone): it works for any contact model in the toolbox that builds its
    forces from geometry pairs (contact_model.pairs with penetration(), and
    force_fn), whatever the force law.

    Note that sticking does not limit the force ratio below mu: with a small
    transition velocity the friction law reaches nearly mu at a few mm/s of
    creep, which this constraint allows. "No slip" means the foot stays put,
    not that its force must be near vertical.

    MODES
    -----
    "node" : one row per contact per node (default). No sliding at any
             instant.
    "mean" : one row per contact, s averaged over the nodes: bounds the
             total sliding dissipation of each contact over the window and
             tolerates brief slip, e.g. at touchdown.

    The rows are margins 1 - s/eps >= 0 (bounds [0, +inf)), the same
    convention as contact_share and hip_height, so a positive constraint
    weight cannot move the limit.

    Parameters
    ----------
    contacts : list of str, optional
        Contact geometries to constrain. Default: every contact in the model.
    eps : float, optional
        Limit on s, see above. Default 0.02.
    mode : {"node", "mean"}, optional
        Default "node".
    v_ref : float, optional
        Reference speed, m/s. Default: the prescribed speed (bounds.speed)
        when the problem has one, else the Froude speed sqrt(g L) of the
        model's characteristic length.
    f_smooth : float, optional
        Smoothing of the positive part of F_n, as a fraction of W.
        Default 1e-3.
    v_smooth : float, optional
        Smoothing of the slip norm, m/s:
        slip = sqrt(|v_t|^2 + v_smooth^2) - v_smooth, zero at rest and
        differentiable. Default: the contact model's transition velocity,
        else 1e-3 * v_ref.
    """

    def __init__(self, model, settings, args):
        self.model = model
        self.settings = settings.copy()
        self.args = args or {}

        cm = getattr(model, "contact_model", None)
        if cm is None or not hasattr(cm, "pairs") or not hasattr(cm, "force_fn"):
            raise ValueError(
                "no_slip needs a model whose contact model is built from "
                "geometry pairs (contact_model.pairs and force_fn).")

        # Contributions in force_fn row order: each pair's feature, then its
        # `other` unless that is the ground (HuntCrossley.process_eom).
        contrib_names, feature_row, pair_of = [], [], {}
        for p, (feature, other) in enumerate(cm.pairs):
            feature_row.append(len(contrib_names))
            contrib_names.append(feature.name)
            pair_of.setdefault(feature.name, p)
            if other.parent_body != "ground_frame":
                contrib_names.append(other.name)
                pair_of.setdefault(other.name, p)

        wanted = self.args.get("contacts") or list(pair_of)
        missing = [c for c in wanted if c not in pair_of]
        if missing:
            raise ValueError(f"no_slip: unknown contacts {missing}. "
                             f"Available: {list(pair_of)}")
        self.contacts = list(wanted)
        pairs = [pair_of[c] for c in self.contacts]
        self.pair_idx = jnp.asarray(pairs, dtype=jnp.int32)
        # Normal force and slip are taken on the pair's feature; for a
        # body-body pair the `other` side sees the same magnitudes.
        self.force_rows = jnp.asarray([feature_row[p] for p in pairs], dtype=jnp.int32)

        self.mode = str(self.args.get("mode", "node")).lower()
        if self.mode not in ("node", "mean"):
            raise ValueError(f"no_slip: unknown mode '{self.mode}'. Valid options: "
                             "'node' (every node), 'mean' (average over nodes).")
        self.eps = float(self.args.get("eps", 0.02))
        if self.eps <= 0:
            raise ValueError("no_slip: eps must be positive.")

        g_mag = float(np.abs(model.default_constants.g).max())
        self.body_weight = float(np.sum(model.default_constants.mass) * g_mag)
        if self.body_weight <= 0:
            raise ValueError("no_slip: model has no mass.")
        self.v_ref = self._reference_speed(g_mag)
        self.f_smooth = float(self.args.get("f_smooth", 1e-3)) * self.body_weight
        v_s = self.args.get("v_smooth")
        if v_s is None:
            v_s = getattr(cm, "v_t", None) or 1e-3 * self.v_ref
        self.v_smooth = float(v_s)

        # Slip velocity and contact normal per pair, from the same geometry
        # the force law uses: one fused lambdify, (n_pairs, 6) = [v_t | n].
        from sympy import Matrix, lambdify
        rows = []
        for feature, other in cm.pairs:
            pen = feature.penetration(other)
            rows.append(Matrix.vstack(Matrix(pen["tangential_velocity"]),
                                      Matrix(pen["normal"])).T)
        self._kin_fn = lambdify(model._symbols, Matrix.vstack(*rows),
                                modules="jax", cse=True, docstring_limit=2)
        self._force_fn = cm.force_fn

        self.nnodes = int(self.settings.get("nnodes"))
        self.nvpn = int(model.opt_states.size())
        self.n_contacts = len(self.contacts)

        # Exact sparsity. A contact's load and slip at a node depend only on
        # that node's state block (columns node * nvpn + 0..nvpn-1, blocks
        # laid out q, qd, gc_model, actuator_model as in contact_share).
        nc, nn, nv = self.n_contacts, self.nnodes, self.nvpn
        block = np.arange(nv)
        if self.mode == "node":       # row = node * nc + contact
            rows_ = np.repeat(np.arange(nn * nc), nv)
            cols_ = (np.repeat(np.arange(nn), nc * nv) * nv
                     + np.tile(block, nn * nc))
        else:                         # row = contact; data ordered (contact, node, col)
            rows_ = np.repeat(np.arange(nc), nn * nv)
            cols_ = np.tile((np.arange(nn)[:, None] * nv + block[None, :]).reshape(-1), nc)
        self._rows = jnp.asarray(rows_, dtype=int)
        self._cols = jnp.asarray(cols_, dtype=int)

    def _reference_speed(self, g_mag):
        v = self.args.get("v_ref")
        if v is None:
            try:
                sp = self.settings.get("bounds", {}).get("speed")
                v = float(np.mean(np.asarray(sp, dtype=float))) if sp is not None else None
            except Exception:
                v = None
        if v is None or v <= 0:
            L = float(np.max(np.abs(
                np.asarray(self.model.default_constants.offset).reshape(-1, 3)).sum(axis=1)))
            v = float(np.sqrt(g_mag * L)) if L > 0 else 1.0
        return float(v)

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Forbids loaded contacts from sliding "
                           "(load-weighted slip below eps).",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "contacts": tuple(self.contacts),
            "pair_idx": self.pair_idx,
            "force_rows": self.force_rows,
            "mode": self.mode,
            "eps": self.eps,
            "v_ref": self.v_ref,
            "body_weight": self.body_weight,
            "f_smooth": self.f_smooth,
            "v_smooth": self.v_smooth,
            "nnodes": self.nnodes,
            "ncons": self.get_n_constraints(),
            "nnz": self.get_nnz(),
        }

    def get_confun(self):
        """:return: The constraint function."""
        fun = partial(confun, model=self.model, force_fn=self._force_fn,
                      kin_fn=self._kin_fn, settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_jacobian(self):
        """:return: The Jacobian of the constraint function."""
        fun = partial(jacobian, model=self.model, force_fn=self._force_fn,
                      kin_fn=self._kin_fn, settings=self.settings, info=self._get_info(),
                      rows=self._rows, cols=self._cols)
        return jax.jit(fun)

    def get_n_constraints(self):
        """One row per contact and node ("node"), or per contact ("mean")."""
        if self.mode == "node":
            return self.n_contacts * self.nnodes
        return self.n_contacts

    def get_nnz(self):
        """Exact: each node's state block appears once per contact, in its own
        row ("node") or in the contact's single row ("mean")."""
        return self.n_contacts * self.nnodes * self.nvpn

    def get_bounds(self):
        """One-sided margins >= 0. 2e19 is IPOPT's infinity."""
        n = self.get_n_constraints()
        return np.zeros(n), np.full(n, 2e19)


# ======================================================================
# evaluation
# ======================================================================
def _materialise(states, model):
    """Fill the derived fields the optimizer leaves as None. force_fn and
    kin_fn are lambdified over the full model symbols; contact forces and
    slip depend on q and qd only, so zeros are correct for the rest."""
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


def _node_states(states_list, info):
    """States of the first nnodes nodes, always with a leading node axis."""
    s = states_list.states if hasattr(states_list, "states") else states_list
    if jnp.asarray(s.q).ndim == 1:
        return jax.tree_util.tree_map(lambda x: x[None], s)
    return s[: info["nnodes"]]


def _node_measure(node_states, model, force_fn, kin_fn, info):
    """Load-weighted slip s of every selected contact at one node, (n_contacts,)."""
    filled = _materialise(node_states, model)
    s_flat = filled.filter("model").flatten()
    c_flat = model.default_constants.filter("model").flatten()
    F = jnp.asarray(force_fn(*s_flat, *c_flat))[info["force_rows"]]     # (nc, 3)
    K = jnp.asarray(kin_fn(*s_flat, *c_flat))[info["pair_idx"]]         # (nc, 6)
    v_t, n = K[:, :3], K[:, 3:]
    f_n = jnp.sum(F * n, axis=1)                                         # normal force, N
    d = info["f_smooth"]
    f_pos = 0.5 * (f_n + jnp.sqrt(f_n ** 2 + d ** 2))
    vs = info["v_smooth"]
    slip = jnp.sqrt(jnp.sum(v_t ** 2, axis=1) + vs ** 2) - vs
    return (f_pos / info["body_weight"]) * (slip / info["v_ref"])


def slip_measure(states_list, model, force_fn, kin_fn, info):
    """s for every node and selected contact, (nnodes, n_contacts). vmap over
    nodes, so compile time does not grow with nnodes."""
    s = _node_states(states_list, info)
    return jax.vmap(lambda ns: _node_measure(ns, model, force_fn, kin_fn, info))(s)


def confun(states_list, globals_dict, model, force_fn, kin_fn, settings, info):
    """
    Margins 1 - s/eps, non-negative when no loaded contact slides.
    Rows: node-major (node * n_contacts + contact) in "node" mode, one per
    contact in "mean" mode.

    param globals_dict: unused, load and slip depend on the state alone.
    """
    S = slip_measure(states_list, model, force_fn, kin_fn, info)
    if info["mode"] == "mean":
        S = jnp.mean(S, axis=0)
    return 1.0 - S.reshape(-1) / info["eps"]


def jacobian(states_list, globals_dict, model, force_fn, kin_fn, settings, info,
             rows, cols):
    """
    Sparse (rows, cols, data) Jacobian with exact node-block sparsity: per
    node, the derivative of every contact's s with respect to that node's
    state block (q, qd, gc_model, actuator_model), by autodiff, vmapped over
    nodes.
    """
    s = _node_states(states_list, info)

    def node_jac(ns):
        J = jax.jacobian(lambda x: _node_measure(x, model, force_fn, kin_fn, info))(ns)
        return jnp.concatenate((J.q, J.qd, J.gc_model, J.actuator_model), axis=-1)

    D = jax.vmap(node_jac)(s) / (-info["eps"])          # (nnodes, nc, nvpn)
    if info["mode"] == "mean":
        D = jnp.transpose(D, (1, 0, 2)) / D.shape[0]    # (nc, nnodes, nvpn)
    return rows, cols, D.reshape(-1)