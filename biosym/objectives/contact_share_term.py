import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives.base_objective import BaseObjective


class Objective(BaseObjective):
    """
    Objective term penalising contacts that carry too little load.

    Two claims can be made here, and they are different enough that mixing
    them in one formula would make neither checkable. `mode` picks which.

    mode = "share" (default)
        Every named contact must carry at least `f_min` of body weight
        "averaged over the cycle". 
        A standing animal supports itself on all determined feet, and a walking one
        still loads each of them at some point in the stride. The average is
        what makes it usable during locomotion; a swing limb carries zero
        at any single instant, so an instantaneous version would fight
        walking itself. For a single-node standing problem the average is
        the instant.

        The cycle average is also this mode's blind spot: one brief hard
        impact satisfies it exactly as well as continuous support, so it
        does not distinguish a walk from a hop.

    mode = "support"
        At *every node*, the named contacts together must carry at least
        `f_min` of body weight. This is the "never airborne" claim, and it
        is what separates a walk from a hop or a bound: during a flight
        phase the total is zero, so no amount of averaging can hide it. It
        says nothing about which limb is down, so it prejudges neither the
        footfall pattern nor the gait, only that something is supporting
        the animal at all times.

    Both modes are one-sided and exactly zero once the requirement is met;
    neither prescribes how load is shared among the contacts that do bear
    it. Which contacts are named is the modelling assumption, and it lives
    in the configuration rather than here.

    Parameters
    ----------
    contacts : list of str
        Names of the contact geometries to include.
    mode : {"share", "support"}, optional
        Which claim to enforce, as above. Default "share".
    f_min : float, optional
        Minimum vertical force as a fraction of body weight: per contact and
        cycle-averaged in "share" mode, summed over contacts and per node in
        "support" mode. Default 0.05, which suits "share"; "support" wants
        something nearer 0.3, since it is a total across limbs rather than a
        per-limb share.
    beta : float, optional
        Sharpness of the smoothed hinge, in units of 1/(fraction of body
        weight). Default 200. A plain max(0, .) has a kink at the threshold
        that degrades IPOPT's line search.
    axis : int, optional
        Index of the vertical axis in the ground frame. Default 1 (y up).
    """

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings

        contact_model = getattr(model, "contact_model", None)
        if contact_model is None:
            raise ValueError("contact_share_term needs a model with a contact model.")

        contrib = []
        for feature, other in contact_model.pairs:
            contrib.append(feature)
            if other.parent_body != "ground_frame":
                contrib.append(other)
        available = [g.name for g in contrib]

        wanted = kwargs.get("contacts")
        if not wanted:
            raise ValueError(
                "contact_share_term needs a 'contacts' list naming the contact "
                f"geometries to include. Available: {available}"
            )
        missing = [c for c in wanted if c not in available]
        if missing:
            raise ValueError(
                f"contact_share_term: unknown contacts {missing}. Available: {available}"
            )

        self.mode = str(kwargs.get("mode", "share")).lower()
        if self.mode not in ("share", "support"):
            raise ValueError(
                f"contact_share_term: unknown mode '{self.mode}'. "
                "Valid options: 'share' (per contact, cycle-averaged), "
                "'support' (total across contacts, per node)."
            )

        self.contacts = list(wanted)
        self.rows = jnp.array([available.index(c) for c in wanted], dtype=jnp.int32)
        self.f_min = float(kwargs.get("f_min", 0.05))
        self.beta = float(kwargs.get("beta", 200))
        self.eps = float(kwargs.get("eps", 1e-2))
        self.axis = int(kwargs.get("axis", 1))
        if self.f_min <= 0:
            raise ValueError("contact_share_term: f_min must be positive.")

        g_mag = float(np.abs(model.default_constants.g).max())
        self.body_weight = float(np.sum(model.default_constants.mass) * g_mag)
        if self.body_weight <= 0:
            raise ValueError("contact_share_term: model has no mass.")

        self._force_fn = contact_model.force_fn

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Penalises contacts carrying less than a minimum "
                           "share of body weight.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "rows": self.rows,
            "mode": self.mode,
            "f_min": self.f_min,
            "beta": self.beta,
            "eps":self.eps,
            "axis": self.axis,
            "body_weight": self.body_weight,
            "n_contacts": len(self.contacts),
        }

    def get_objfun(self):
        """return: The objective function."""
        fun = partial(objfun, model=self.model, force_fn=self._force_fn,
                      settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_gradient(self):
        """return: The gradient of the objective function."""
        fun = partial(objfun, model=self.model, force_fn=self._force_fn,
                      settings=self.settings, info=self._get_info())
        return jax.jit(jax.grad(fun, argnums=[0, 1]))


def _materialise(states, model):
    """Fill the derived fields the optimizer leaves as None.

    force_fn is lambdified over model._symbols and so expects the full model
    state vector, but opt_states drops qdd/tau/ext_forces/ext_torques since
    they are not decision variables. Contact force depends only on q and qd,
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

    Shape (n_nodes, n_contacts). Shared by the objective here and by the
    contact_share constraint, so the two can never drift apart in what they
    measure -- only in how they penalise it.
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


def objfun(states_list, globals_dict, model, force_fn, settings, info):
    """
    Evaluate the objective function.

    param states_list: States for every node.
    param globals_dict: Global variables (unused: this term has no explicit
        time or speed dependence -- any averaging is over nodes).
    param model: biosym model object.
    param force_fn: The contact model's lambdified per-contribution forces.
    param settings: Settings for the objective function.
    param info: Information about the objective function.
    return: The evaluated value of the objective function.
    """
    shares = node_shares(states_list, model, force_fn, settings, info)
    short = shortfall(shares, info)

    u = short / info["f_min"]          # 0 when exactly met, 1 when nothing carried
    b = info["beta"]
    num = jnp.logaddexp(0.0, b * u) / b                          # smooth max(0, u)
    den = jnp.logaddexp(0.0, b * (1.0 - u)) / b + info["eps"]    # smooth max(0, 1-u)

    return jnp.mean(jnp.square(num / den))