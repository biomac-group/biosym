import os
from functools import partial

import jax
import jax.numpy as jnp

from biosym.objectives.base_objective import BaseObjective


DEFAULT_ANGLE_ALIASES = {
    "hip_r": "hip_flexion_r",
    "knee_r": "knee_angle_r",
    "ankle_r": "ankle_angle_r",
    "hip_l": "hip_flexion_l",
    "knee_l": "knee_angle_l",
    "ankle_l": "ankle_angle_l",
}


def _resolve_tracking_names(joints, tracking_data, angle_mapping=None):
    """Resolve model coordinate names to available tracking-data channels."""
    available = set(
        tracking_data.variables.loc[
            tracking_data.variables["type"] == "angle", "name"
        ]
    )
    overrides = {
        str(name).removeprefix("q_"): str(source_name)
        for name, source_name in dict(angle_mapping or {}).items()
    }

    resolved = []
    for joint in joints:
        model_name = str(joint).removeprefix("q_")
        if model_name in overrides:
            resolved.append(overrides[model_name])
        elif model_name in available:
            resolved.append(model_name)
        else:
            resolved.append(DEFAULT_ANGLE_ALIASES.get(model_name, model_name))
    return resolved


class Objective(BaseObjective):
    """
    Objective term for tracking experimental joint angles.
    """

    def __init__(self, model, settings, **kwargs):
        """
        Initialize the objective with experimental joint angle data.

        Parameters
        ----------
        model : biosym model
            Model object containing coordinate metadata.
        settings : dict
            Objective settings. Must include ``nnodes``.
        **kwargs
            Joint-angle tracking options, including shared ``tracking_data`` and
            optional ``exclude`` coordinate names. ``angle_mapping`` may map
            model coordinate names to differently named tracking channels.
        """
        self.model = model
        self.settings = settings
        self.initial_joints = self.model.coordinates.names
        self.n_nodes = self.settings["nnodes"]

        eps = 1e-8  # avoid division by zero

        tracking_data = kwargs.get("tracking_data")
        if tracking_data is None:
            raise ValueError(
                "track_angles requires the shared collocation.tracking_data configuration."
            )

        # exclude certain coordinates from tracking
        exclude_names = {str(name) for name in kwargs.get("exclude", [])}

        # build list of tracked indices (relative to coordinate slice)
        tracked_indices = [
            i
            for i, name in enumerate(self.initial_joints)
            if name not in exclude_names
        ]
        self.tracked_indices = tuple(tracked_indices)  # store as tuple for immutability
        self.joints = [self.initial_joints[i] for i in self.tracked_indices]
        if not self.joints:
            raise ValueError("track_angles has no coordinates left after exclusions.")

        tracking_names = _resolve_tracking_names(
            self.joints,
            tracking_data,
            kwargs.get("angle_mapping"),
        )
        tracking = tracking_data.extract_data("angle", tracking_names)
        if tracking.n_samples != int(self.n_nodes):
            raise ValueError(
                f"Tracking data length mismatch: objective n_nodes={self.n_nodes} "
                f"but angle tracking data has {tracking.n_samples} samples."
            )
        self.q_exp = jnp.stack(
            [jnp.asarray(value) for value in tracking.variables["mean"]], axis=1
        )
        self.q_var = jnp.stack(
            [jnp.asarray(value) for value in tracking.variables["var"]], axis=1
        ) + eps

        self.n_joints = len(self.tracked_indices)
        self.norm_factor = self.n_nodes * self.n_joints

        # attach arrays into a settings dict passed to objfun so signature matches others
        self.obj_settings = {"q_exp": self.q_exp, "q_var": self.q_var}

    def _get_info(self):
        # strip trailing '_mean' from column names to give cleaner joint labels
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Objective term for tracking joint angles against experimental data.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "n_nodes": self.n_nodes,
            "n_joints": self.n_joints,
            "tracked_indices": self.tracked_indices,
            "joints": self.joints,
            "norm_factor": self.norm_factor,
        }

    def get_objfun(self):
        """Return the objective function."""
        fun = partial(
            objfun,
            settings=self.obj_settings,
            info=self._get_info(),
        )
        return jax.jit(fun)

    def get_gradient(self):
        """Return the gradient of the objective function."""
        fun = partial(
            objfun,
            settings=self.obj_settings,
            info=self._get_info(),
        )
        # argnums: 0=states, 1=globals_, so differentiate w.r.t. states and globals
        return jax.jit(jax.grad(fun, argnums=[0, 1]))


def objfun(states, globals_, settings, info):
    """
    Objective function: Track joint angles vs experimental mean.
    """

    # read expected values from settings passed in
    q_exp = settings["q_exp"]
    q_var = settings["q_var"]

    # Extract simulated joint angles from states
    q_sim = states.q[: info["n_nodes"], info["tracked_indices"]]

    # Weighted squared error
    error = (q_sim - q_exp) ** 2 #/ q_var

    return jnp.mean(error)
