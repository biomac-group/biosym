import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives.base_objective import BaseObjective

TRANSLATION_SUFFIXES = ("_tx", "_ty", "_tz")


class Objective(BaseObjective):
    """
    Regularisation term penalising generalised accelerations.

    WHY
    ---
    Effort-only costs leave many motions almost equally cheap, and the solver
    can exploit that with jerky, high-frequency motion (or feet that skid
    between nodes). A small penalty on accelerations is the standard remedy in
    predictive simulation. Keep its weight small, so it
    smooths the motion without deciding it: as a rule of thumb, a modest
    share of the total objective (~10-20%) at the solution.

    TWO MODES
    ---------
    Default (normalize: false): the original behaviour, mean(qdd^2) over all
    coordinates, taking qdd from the states when present. If the optimizer
    leaves qdd as None (it is derived, not a decision variable), it is formed
    from backward differences of qd.

    normalize: true (opt-in): dimensionless and O(1).
      * qdd is formed from backward differences of qd, (qd_k - qd_{k-1}) / h,
        h = dur / (nnodes - 1) -- the acceleration the backward-Euler dynamics
        actually uses -- so the term works without qdd in the states.
      * Rotational coordinates are divided by g / L_ref (rad/s^2), translational
        ones by g (m/s^2), so radians and metres no longer mix and the value
        does not depend on the animal's size.
      * Coordinates can be excluded (e.g. pinned joints, the floating base).

    Parameters
    ----------
    normalize : bool, optional
        Default False (original behaviour).
    L_ref : float, optional
        Length for the rotational scale g / L_ref. Default: the
        glenoacetabular distance (hip to shoulder at the zero pose).
    coordinates : list of str, optional
        Coordinates to include (normalized mode). Default: all.
    exclude : list of str, optional
        Coordinates to leave out (normalized mode), with or without "q_".
    """

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings
        self.normalize = bool(kwargs.get("normalize", False))

        names = list(model.coordinates.names)
        exclude = {c if c.startswith("q_") else f"q_{c}"
                   for c in kwargs.get("exclude", [])}
        wanted = kwargs.get("coordinates")
        if wanted:
            wanted = [c if c.startswith("q_") else f"q_{c}" for c in wanted]
            missing = [c for c in wanted if c not in names]
            if missing:
                raise ValueError(f"acceleration_term: unknown coordinates "
                                 f"{missing}. Available: {names}")
        else:
            wanted = names
        cols = [names.index(c) for c in wanted if c not in exclude]
        if not cols:
            raise ValueError("acceleration_term: no coordinates left to penalise.")
        self.coordinates = [names[i] for i in cols]
        self.cols = jnp.asarray(cols, dtype=jnp.int32)

        g = float(np.abs(np.asarray(model.default_constants.g)).max())
        L_ref = kwargs.get("L_ref")
        if L_ref is None:
            L_ref = _glenoacetabular(model)
        self.L_ref = float(L_ref)
        if self.L_ref <= 0 or g <= 0:
            raise ValueError("acceleration_term: need positive L_ref and gravity.")
        is_t = np.array([names[i].endswith(TRANSLATION_SUFFIXES) for i in cols])
        # Per-coordinate acceleration scale: g for translations, g/L for rotations.
        self.scale = jnp.asarray(np.where(is_t, g, g / self.L_ref))

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Regularization objective on accelerations.",
            "required_variables": None,
            "normalize": self.normalize,
            "cols": self.cols,
            "scale": self.scale,
            "L_ref": self.L_ref,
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


def _qdd_from_qd(qd, dur, nnodes):
    """Backward differences of qd over the first nnodes nodes. (nnodes-1, nq)"""
    h = dur / (nnodes - 1)
    qd = qd[:nnodes]
    return (qd[1:] - qd[:-1]) / h


def objfun(states_list, globals_dict, settings, info):
    """
    Evaluate the objective function.

    :param states_list: States for every node.
    :param globals_dict: Global variables; dur is needed to form qdd from qd.
    :param settings: Settings for the objective function.
    :param info: Information about the objective function.
    :return: The evaluated value of the objective function.
    """
    nnodes = settings["nnodes"]
    if not info["normalize"]:
        qdd = states_list.qdd
        if qdd is None:
            if nnodes < 2:
                return jnp.asarray(0.0)
            qdd = _qdd_from_qd(jnp.asarray(states_list.qd), globals_dict.dur, nnodes)
        return jnp.mean(jnp.square(qdd))

    if nnodes < 2:
        # A single node has no acceleration to form; the term is inert.
        return jnp.asarray(0.0)
    qdd = _qdd_from_qd(jnp.asarray(states_list.qd), globals_dict.dur, nnodes)
    a = qdd[:, info["cols"]] / info["scale"][None, :]
    return jnp.mean(jnp.square(a))