import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives.base_objective import BaseObjective

EPS_FORCE = 1e-12     # smoothing of the force threshold
EPS_WEIGHT = 1e-3     # keeps the force weights' sum away from zero
EPS_STD = 1e-6        # smoothing of the standard deviation's square root
EPS_PENALTY = 1e-6    # smoothing of the penalty's positive part


class Objective(BaseObjective):
    """
    Allows only one heel strike per simulation, so that exactly one gait cycle is simulated.

    Heel-strike variance penalty of the BioMAC-Sim-Toolbox (``heelstrikeVariancePenalty.m``, weight 100 in running3D).
    In a periodic problem the solver could fit two strides into the simulated time. The penalty makes that expensive:
    every foot lands once, and the problem is a single gait cycle.

    For every contact sphere the horizontal positions at which it carries load over the periodic cycle are collected, the
    standard deviation of those positions, weighted by the force above ``force_threshold``, is taken, and
    ``max(0, std - std_limit)**2`` is summed over the spheres and the two horizontal axes. A sphere that touches the
    ground twice per cycle, at two places, is penalised; one that lands once is not. With the half-cycle (mirror) periodicity
    a right sphere's cycle is the right sphere's half cycle followed by its left partner's, shifted by the step
    ``dx = dur * speed`` (the left sphere's lateral position is mirrored).

    Needs a half-cycle periodic problem with a ``speed`` and a ``dur`` global and a ground contact model of contact
    spheres on the feet, right and left in the same order (as the SIPP model has them).

    Parameters
    ----------
    force_threshold : float, optional
        Vertical force [body weights] above which a sphere counts as loaded. Default 0.05.
    std_limit : float, optional
        Standard deviation [m] below which no penalty applies. Default 0.03 (running3D.m).
    """

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings
        self.n_nodes = int(settings["nnodes"])
        self.force_threshold = float(kwargs.get("force_threshold", 0.05))
        self.std_limit = float(kwargs.get("std_limit", 0.03))

        contact = getattr(model.gc_model, "inner", model.gc_model)
        if not hasattr(contact, "_contributions"):
            raise ValueError("heelstrike_variance_term needs a ground contact model of contact spheres.")
        self.contact = contact
        sides = {"r": [], "l": []}
        for k, g in enumerate(contact._contrib_geo):
            body = str(contact.geometries[int(g)].parent_body)
            if body[-2:] in ("_r", "_l"):
                sides[body[-1]].append(k)
        if not sides["r"] or len(sides["r"]) != len(sides["l"]):
            raise ValueError("heelstrike_variance_term: needs as many right as left contact spheres, found "
                             f"{len(sides['r'])} and {len(sides['l'])}.")
        self.right, self.left = np.array(sides["r"]), np.array(sides["l"])
        self.body_weight = float(model.reference_body_weight())
        self.obj_settings = {"constants": model.default_constants}

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Heel-strike variance penalty (BioMAC toolbox).",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "n_nodes": self.n_nodes,
            "right": jnp.asarray(self.right),
            "left": jnp.asarray(self.left),
            "body_weight": self.body_weight,
            "force_threshold": self.force_threshold,
            "std_limit": self.std_limit,
        }

    def _bound(self):
        return partial(objfun, contact=self.contact, settings=self.obj_settings, info=self._get_info())

    def get_objfun(self):
        return jax.jit(self._bound())

    def get_gradient(self):
        return jax.jit(jax.grad(self._bound(), argnums=[0, 1]))


def _sphere_loads(node, contact, constants):
    """Vertical force [N] and horizontal positions (x, z) [m] of every contact sphere at one node."""
    consts = constants.filter("model").to_array()
    forces, _, positions, _, _ = contact._contributions(node.q, node.qd, consts)
    return forces[:, 1], positions[:, 0], positions[:, 2]


def _std_penalty(force, coordinate, info):
    """Squared excess of the force-weighted standard deviation of ``coordinate`` over the limit."""
    active = force - info["force_threshold"]
    active = 0.5 * (active + jnp.sqrt(active ** 2 + EPS_FORCE))
    weight = jnp.sum(active) + EPS_WEIGHT
    mean = jnp.sum(active * coordinate) / weight
    std = jnp.sqrt(jnp.sum(active * (coordinate - mean) ** 2) / weight + EPS_STD)
    excess = std - info["std_limit"]
    return (0.5 * (excess + jnp.sqrt(excess ** 2 + EPS_PENALTY))) ** 2


def objfun(states, globals_, contact, settings, info):
    """
    Sum over the contact spheres of the squared excess standard deviation of the loaded positions.

    Parameters
    ----------
    states : States
        Batched optimization states; the first ``nnodes`` are the half cycle.
    globals_ : Globals
        Provides ``dur`` and ``speed``.
    contact : BaseContact
        The ground contact model with per-sphere kinematics.
    settings : dict
        Fixed model constants.
    info : dict
        Sphere indices, body weight, force threshold and standard deviation limit.

    Returns
    -------
    jax.Array
        Scalar penalty.
    """
    nodes = states[: info["n_nodes"]]
    fy, x, z = jax.vmap(lambda s: _sphere_loads(s, contact, settings["constants"]))(nodes)
    fy = fy / info["body_weight"]
    speed = jnp.ravel(globals_.speed)
    step = jnp.ravel(globals_.dur)[0] * speed
    dx = step[0]
    dz = step[1] if speed.shape[0] > 1 else 0.0

    total = 0.0
    for r, l in zip(np.asarray(info["right"]), np.asarray(info["left"])):
        force = jnp.concatenate([fy[:, l], fy[:, r]])
        total = total + _std_penalty(force, jnp.concatenate([x[:, l] + dx, x[:, r]]), info)
        total = total + _std_penalty(force, jnp.concatenate([-z[:, l] + dz, z[:, r]]), info)
    return total
