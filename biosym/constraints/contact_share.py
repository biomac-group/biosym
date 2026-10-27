import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.constraints.base_constraint import BaseConstraint


class Constraint(BaseConstraint):
    """
    Constraint requiring contacts to carry a minimum share of body weight.

    Every named contact must carry at least f_min of body weight (mode
    "share"), or the named contacts together must at every node (mode
    "support"). The load is read by node_shares/shortfall below.

    Why enforce rather than price: a bounded penalty can always be bought.
    e.g., in a quadrupedal standing problem the rearing solutions 
    (forelimbs in the air, hindlimbs supporting) satisfy equilibrium 
    exactly and pay a fixed, affordable price for the lifted feet, 
    which makes them a strong local minimum however the weights are set. 
    As a constraint that whole family is infeasible instead, 
    so the solver cannot settle there at all.

    Modes
    -----
    "share" (default)
        Per contact, averaged over the nodes. A standing animal supports
        itself on all named feet, and a walking one loads each of them at
        some point in the stride. The average is what makes it usable during
        locomotion: a swing limb carries zero at any single instant. For a
        single-node standing problem the average is the instant. Blind spot:
        one brief hard impact satisfies it as well as continuous support.
    "support"
        The total across the named contacts, at every node: the "never
        airborne" claim, which separates a walk from a hop or a bound. It
        says nothing about which limb is down. f_min is then a total across
        limbs, so it wants something nearer 0.3 than 0.05.

    The requirement is stated as a one-sided inequality: the residual is the
    margin (share - f_min) / f_min and get_bounds returns cl = 0, cu = +inf.
    Constraint weights must be positive; a positive scaling leaves the
    feasible set unchanged, a negative one would flip the inequality.

    Parameters
    ----------
    contacts : list of str
        Names of the contact geometries to include.
    mode : {"share", "support"}, optional
        Default "share".
    f_min : float, optional
        Minimum vertical force as a fraction of body weight. Default 0.05.
    axis : int, optional
        Index of the vertical axis in the ground frame. Default 1 (y up).
    """

    def __init__(self, model, settings, args):
        self.model = model
        self.settings = settings.copy()
        self.args = args or {}

        contact_model = getattr(model, "contact_model", None)
        if contact_model is None:
            raise ValueError("contact_share needs a model with a contact model.")

        contrib = []
        for feature, other in contact_model.pairs:
            contrib.append(feature)
            if other.parent_body != "ground_frame":
                contrib.append(other)
        available = [g.name for g in contrib]

        wanted = self.args.get("contacts")
        if not wanted:
            raise ValueError(
                "contact_share needs a 'contacts' list naming the contact "
                f"geometries to include. Available: {available}"
            )
        missing = [c for c in wanted if c not in available]
        if missing:
            raise ValueError(
                f"contact_share: unknown contacts {missing}. Available: {available}"
            )

        self.mode = str(self.args.get("mode", "share")).lower()
        if self.mode not in ("share", "support"):
            raise ValueError(
                f"contact_share: unknown mode '{self.mode}'. Valid options: "
                "'share' (per contact, cycle-averaged), 'support' (total "
                "across contacts, per node)."
            )

        self.contacts = list(wanted)
        self.rows = jnp.array([available.index(c) for c in wanted], dtype=jnp.int32)
        self.f_min = float(self.args.get("f_min", 0.05))
        self.axis = int(self.args.get("axis", 1))
        if self.f_min <= 0:
            raise ValueError("contact_share: f_min must be positive.")

        g_mag = float(np.abs(model.default_constants.g).max())
        self.body_weight = float(np.sum(model.default_constants.mass) * g_mag)
        if self.body_weight <= 0:
            raise ValueError("contact_share: model has no mass.")

        self._force_fn = contact_model.force_fn
        self.nvpn = model.opt_states.size()

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Requires contacts to carry a minimum share of "
                           "body weight.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "rows": self.rows,
            "mode": self.mode,
            "f_min": self.f_min,
            "axis": self.axis,
            "body_weight": self.body_weight,
            "n_contacts": len(self.contacts),
            "ncons": self.get_n_constraints(),
            "nnz": self.get_nnz(),
        }

    def get_confun(self):
        """:return: The constraint function."""
        fun = partial(confun, model=self.model, force_fn=self._force_fn,
                      settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_jacobian(self):
        """:return: The Jacobian of the constraint function."""
        fun = partial(jacobian, model=self.model, force_fn=self._force_fn,
                      settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_n_constraints(self):
        """One row per contact in "share" mode (its cycle mean), one row per
        node in "support" mode (the total at that node)."""
        if self.mode == "share":
            return len(self.contacts)
        return self.settings.get("nnodes")

    def get_nnz(self):
        """Declared fully dense: a contact force at any node depends on that
        node's whole state block, and in "share" mode the cycle mean ties
        every row to every node. Hand-deriving the true sparsity would save
        little here (a few thousand entries) and is easy to get wrong, so
        this trades some sparsity for correctness by construction -- the same
        trade MultiActuator.jacobian documents for its own block."""
        return self.get_n_constraints() * self.settings.get("nnodes_dur") * self.nvpn

    def get_bounds(self):
        """One-sided: margin >= 0. 2e19 is IPOPT's infinity."""
        n = self.get_n_constraints()
        return np.zeros(n), np.full(n, 2e19)

# ----------------------------------------------------------------------
# Measurement helpers (formerly in objectives/contact_share_term.py).
# ----------------------------------------------------------------------
def _materialise(states, model):
    """Fill the derived fields the optimizer leaves as None.

    force_fn takes the full model state vector (model._symbols order), but
    opt_states drops qdd/tau/ext_forces/ext_torques since they are not
    decision variables. Contact force depends only on q and qd,
    so zeros are correct here.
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


def node_shares(states_list, model, force_fn, settings, info):
    """Vertical force at each named contact, per node, as a fraction of BW.

    Shape (n_nodes, n_contacts).
    """
    s = states_list.states if hasattr(states_list, "states") else states_list
    c_flat = model.default_constants.filter("model").flatten()
    nnodes = settings["nnodes"]

    def node_forces(node_states):
        s_flat = _materialise(node_states, model).filter("model").flatten()
        forces = jnp.asarray(force_fn(*s_flat, *c_flat))     # (n_contrib, 3)
        return forces[info["rows"], info["axis"]]

    q = jnp.asarray(s.q)
    if q.ndim == 1:
        fy = node_forces(s)[None, :]
    else:
        # vmap rather than a Python loop over nodes: the loop would inline one
        # copy of the contact force expression per node into the traced graph,
        # so compile time (and the gradient's) grows linearly with nnodes --
        # minutes at 20 nodes. vmap traces the body once and batches it.
        fy = jax.vmap(node_forces)(s[:nnodes])
    return fy / info["body_weight"]


def shortfall(shares, info):
    """How far short of the requirement each row falls, positive when unmet.

    "share" gives one row per contact (its cycle mean); "support" gives one
    row per node (the total across contacts at that node).
    """
    if info["mode"] == "share":
        return info["f_min"] - jnp.mean(shares, axis=0)
    return info["f_min"] - jnp.sum(shares, axis=1)


def _margin(states_list, model, force_fn, settings, info):
    """(share - f_min) / f_min, per row.

    Negative when the requirement is unmet, zero at the threshold, positive
    when exceeded. Paired with get_bounds' cl = 0, cu = +inf, this is a
    genuine one-sided inequality.

    The margin has a gradient of constant scale everywhere, so contacts at
    the threshold become active rows with nonzero multipliers and contacts
    well loaded become inactive, which is what an inequality should do.
    """
    shares = node_shares(states_list, model, force_fn, settings, info)
    return -shortfall(shares, info) / info["f_min"]


def confun(states_list, globals_dict, model, force_fn, settings, info):
    """
    Evaluate the constraint function.

    param states_list: States for every node.
    param globals_dict: Global variables (unused: contact force depends on
        pose and velocity alone, not on duration or speed).
    param model: biosym model object.
    param force_fn: The contact model's per-contribution forces (force_fn).
    param settings: Settings for the constraint.
    param info: Information about the constraint.
    return: The constraint residual, zero when the requirement is met.
    """
    return _margin(states_list, model, force_fn, settings, info)


def jacobian(states_list, globals_dict, model, force_fn, settings, info):
    """
    Sparse (rows, cols, data) Jacobian of the constraint function.

    Taken by autodiff of confun rather than derived by hand: the chain from a
    joint angle through the contact geometry to a Hunt-Crossley force is long
    enough that a hand-written version would be a liability, and this block is
    small compared with the dynamics one.

    Column convention matches the rest of the toolbox: per-node state blocks
    laid out q, qd, gc_model, actuator_model, node index varying slowest, so
    column = node * nvpn + index_within_node. No globals column, since the
    residual has no dur/speed dependence.
    """
    jac = jax.jacobian(
        lambda sl: _margin(sl, model, force_fn, settings, info)
    )(states_list)

    dense = jnp.concatenate(
        (jac.q, jac.qd, jac.gc_model, jac.actuator_model), axis=-1
    )                                        # (ncons, nnodes_dur, nvpn)
    ncons = dense.shape[0]
    dense = dense.reshape(ncons, -1)
    n_cols = dense.shape[1]

    rows = jnp.repeat(jnp.arange(ncons, dtype=int), n_cols)
    cols = jnp.tile(jnp.arange(n_cols, dtype=int), ncons)
    return rows, cols, dense.reshape(-1)