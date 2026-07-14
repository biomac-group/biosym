import os
from functools import partial

import jax
import jax.numpy as jnp

from biosym.objectives.base_objective import BaseObjective
from biosym.objectives.tracking_utils import (
    get_slope_deg,
    load_joint_angle_tracking_data,
    split_mean_var_columns,
    validate_tracking_length,
)
from biosym.utils import read_mot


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
            Joint-angle tracking options, including ``ik_file``, ``grf_file``,
            ``presegmented``, ``presegmented_file``, ``slope`` or
            ``slope_deg``, and ``exclude``.
        """
        self.model = model
        self.settings = settings
        self.initial_joints = self.model.coordinates.names
        self.n_nodes = self.settings["nnodes"]

        eps = 1e-8  # avoid division by zero

        # read grf file from yaml either as pre-segmented mean/var or raw data
        preseg_file_path = kwargs.get("presegmented_file")
        preseg = bool(kwargs.get("presegmented"))

        slope_deg = get_slope_deg(kwargs)

        if preseg:
            print("Using pre-segmented joint angle data from", preseg_file_path)
            gait_joint_angles = read_mot(preseg_file_path)
        else:
            gait_joint_angles = load_joint_angle_tracking_data(
                kwargs,
                self.n_nodes,
                slope_deg,
            )
        q_mean_df, q_var_df = split_mean_var_columns(gait_joint_angles)

        # number of rows (time points) must match n_nodes
        validate_tracking_length(q_mean_df, self.n_nodes, "angle")

        # exclude certain coordinates from tracking
        exclude = kwargs.get("exclude")
        exclude_names_list = []
        if exclude is not None:
            for e in exclude:
                exclude_names_list.append(e)

        # build list of tracked indices (relative to coordinate slice)
        tracked_indices = [
            i
            for i, name in enumerate(self.initial_joints)
            if name not in exclude_names_list
        ]
        self.tracked_indices = tuple(tracked_indices)  # store as tuple for immutability

        # index pandas DataFrame by integer positions
        cols = list(self.tracked_indices)
        self.q_exp = jnp.asarray(
            q_mean_df.iloc[:, cols].values
        )  # shape (n_points, n_tracked)
        self.q_var = jnp.asarray(q_var_df.iloc[:, cols].values) + eps

        self.n_joints = len(self.tracked_indices)
        self.joints = [self.initial_joints[i] for i in self.tracked_indices]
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
        # argnums: 0=states, 1=globals_dict, so differntiate w.r.t. states and globals
        return jax.jit(jax.grad(fun, argnums=[0, 1]))


def objfun(states_list, globals_dict, settings, info):
    """
    Objective function: Track joint angles vs experimental mean.
    """

    # read expected values from settings passed in
    q_exp = settings["q_exp"]
    q_var = settings["q_var"]

    # Extract simulated joint angles from states
    q_sim = states_list.q[: info["n_nodes"], info["tracked_indices"]]

    # Weighted squared error
    error = (q_sim - q_exp) ** 2 #/ q_var

    return jnp.mean(error)
