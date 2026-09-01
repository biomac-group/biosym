import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives.base_objective import BaseObjective


class Objective(BaseObjective):
    """
    Objective term penalising contact points that carry no load.

    A standing or walking animal supports itself on all of its feet. This term
    penalises any named contact point whose vertical ground reaction, averaged
    over the cycle, falls below a minimum share of body weight. It is one-sided
    and exactly zero once every named contact meets the threshold; it does
    not prescribe how load is shared among the contacts that do bear weight. 
    Which contacts are named is the modelling assumption, and it lives in the
    configuration rather than here.

    During walking a swing limb must carry zero, so an instantaneous penalty 
    would fight locomotion itself --> Averaged over a stride
    For a single-node standing problem the average is the instant.

    Parameters
    ----------
    contacts : list of str
        Names of the contact geometries to penalise.
    f_min : float, optional
        Minimum cycle-averaged vertical force per named contact, as a fraction
        of body weight. Default 0.05.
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
                f"geometries to penalise. Available: {available}"
            )
        missing = [c for c in wanted if c not in available]
        if missing:
            raise ValueError(
                f"contact_share_term: unknown contacts {missing}. Available: {available}"
            )

        self.contacts = list(wanted)
        self.rows = jnp.array([available.index(c) for c in wanted], dtype=jnp.int32)
        self.f_min = float(kwargs.get("f_min", 0.05))
        self.beta = float(kwargs.get("beta", 200.0))
        self.axis = int(kwargs.get("axis", 1))

        g_mag = float(np.abs(model.default_constants.g).max())
        self.body_weight = float(np.sum(model.default_constants.mass) * g_mag)
        if self.body_weight <= 0:
            raise ValueError("contact_share_term: model has no mass.")

        self._force_fn = contact_model.force_fn

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Penalises contact points carrying less than a minimum "
                           "share of body weight.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "rows": self.rows,
            "f_min": self.f_min,
            "beta": self.beta,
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


def objfun(states_list, globals_dict, model, force_fn, settings, info):
    """
    Evaluate the objective function.

    param states_list: States for every node.
    param globals_dict: Global variables (unused: this term has no explicit
        time or speed dependence -- the cycle average is over nodes).
    param model: biosym model object.
    param force_fn: The contact model's lambdified per-contribution forces.
    param settings: Settings for the objective function.
    param info: Information about the objective function.
    return: The evaluated value of the objective function.
    """
    s = states_list.states if hasattr(states_list, "states") else states_list
    constants = model.default_constants
    c_flat = constants.filter("model").flatten()
    nnodes = settings["nnodes"]

    def node_forces(node_states):
        s_flat = _materialise(node_states, model).filter("model").flatten()
        forces = jnp.asarray(force_fn(*s_flat, *c_flat))     # (n_contrib, 3)
        return forces[info["rows"], info["axis"]]

    q = jnp.asarray(s.q)
    if q.ndim == 1:
        mean_force = node_forces(s)
    else:
        # Mean over nodes, not per-node penalties summed: a foot may carry
        # nothing at any single instant of a stride without that being a fault.
        mean_force = jnp.mean(
            jnp.stack([node_forces(s[k]) for k in range(nnodes)]), axis=0
        )

    shortfall = info["f_min"] - mean_force / info["body_weight"]

    # Smoothed hinge: ~shortfall where the contact is underloaded, ~0 where it
    # is not, and differentiable across the threshold. jnp.logaddexp keeps this
    # stable for large positive beta*shortfall, where a naive log(1 + exp(.))
    # would overflow.
    hinge = jnp.logaddexp(0.0, info["beta"] * shortfall) / info["beta"]

    # Normalised by f_min**2, the value of the hinge when a contact carries
    # nothing at all, so the term runs 0 (satisfied) to 1 (fully unloaded)
    # regardless of how f_min is set.
    return jnp.sum(jnp.square(hinge / info["f_min"])) / info["n_contacts"]