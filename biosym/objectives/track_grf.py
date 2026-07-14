import os
from functools import partial

import jax
import jax.numpy as jnp

from biosym.objectives.base_objective import BaseObjective
from biosym.objectives.tracking_utils import (
    get_slope_deg,
    load_grf_tracking_data,
    split_mean_var_columns,
    validate_tracking_length,
)
from biosym.utils import read_mot


class Objective(BaseObjective):
    """
    Objective term for tracking experimental ground reaction force vectors.

    Only tracks force-vector (``_v``) components, not force points or torques.
    """

    def __init__(self, model, settings, **kwargs):
        """
        Initialize the objective with experimental ground reaction force data.

        Parameters
        ----------
        model : biosym model
            Model object containing external-force metadata and default constants.
        settings : dict
            Objective settings. Must include ``nnodes``.
        **kwargs
            GRF tracking options, including ``grf_file``, ``presegmented``,
            ``presegmented_file``, ``slope`` or ``slope_deg``, and ``2d``.
        """
        self.model = model
        self.settings = settings
        self.n_nodes = self.settings["nnodes"]
        self.n_grfs = self.model.ext_forces.n
        self.norm_factor = self.n_nodes * self.n_grfs

        slope_deg = get_slope_deg(kwargs)

        # read grf file from yaml either as pre-segmented mean/var or raw data
        preseg_file_path = kwargs.get("presegmented_file")
        preseg = bool(kwargs.get("presegmented"))

        if preseg:
            # Treat file_path as a CSV that already contains mean/var columns
            grf_df = read_mot(preseg_file_path)
        else:
            grf_df = load_grf_tracking_data(kwargs, self.n_nodes, slope_deg)

        # Filter to only velocity forces (_v columns)
        grf_mean_df, grf_var_df = split_mean_var_columns(
            grf_df,
            mean_regex="_v.*_mean",
            var_regex="_v.*_var",
        )

        # number of rows (time points) must match n_nodes
        validate_tracking_length(grf_mean_df, self.n_nodes, "grf")

        # If 2D mode is enabled, set the experimental Z-force to zero
        is_2d = bool(kwargs.get("2d", False))
        if is_2d:
            # Find columns corresponding to Z-direction forces (e.g., '1_ground_force_vz_mean')
            z_cols = [col for col in grf_mean_df.columns if "vz" in col.lower()]
            if z_cols:
                # Set the target mean to zero for these columns
                grf_mean_df[z_cols] = 0.0

                # Also set a small variance for these columns to create a strong penalty
                # for any deviation from zero in the simulation.
                z_var_cols = [col.replace("_mean", "_var") for col in z_cols]
                for var_col in z_var_cols:
                    if var_col in grf_var_df.columns:
                        grf_var_df[var_col] = 1e-4  # Small variance for tight tracking to zero

        self.grf_exp = jnp.asarray(grf_mean_df.values)
        self.grf_var = jnp.asarray(grf_var_df.values) + 1e-8

        # attach arrays into a settings dict passed to objfun so signature matches others
        self.obj_settings = {
            "grf_exp": self.grf_exp,
            "grf_var": self.grf_var,
        }

    def _get_info(self):
        # Provide info used by objfun and gradient builder
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Objective term for tracking GRFs against experimental data.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "n_nodes": self.n_nodes,
            "n_grfs": self.n_grfs,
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
    Objective function: Track GRF velocity forces (only) vs experimental mean/var.

    Only tracks velocity forces (_v), excludes points (_p) and torques.

    Data alignment:
      Both grf_exp and grf_sim have shape (n_nodes, n_v_grfs) where n_v_grfs = 3 or 6 for 2D/3D.
      Column ordering is [LEFT_vx, LEFT_vy, LEFT_vz, RIGHT_vx, RIGHT_vy, RIGHT_vz]:
        - grf_exp columns: [1_ground_force_vx, 1_ground_force_vy, 1_ground_force_vz,
                            ground_force_vx, ground_force_vy, ground_force_vz]
          (force plate 1 = LEFT foot, force plate 2 = RIGHT foot)
        - grf_sim columns: [f_foot_l_x, f_foot_l_y, f_foot_l_z,
                            f_foot_r_x, f_foot_r_y, f_foot_r_z]
          (from model.ext_forces.names, determined by parser.get_external_forces_bodies())
    """

    # read expected values from settings passed in
    grf_exp = settings["grf_exp"]
    grf_var = settings["grf_var"]

    # Simulated GRFs from the structured state vector.
    grf_sim = states_list.ext_forces[: info["n_nodes"], : info["n_grfs"]]

    # Weighted squared error
    error = (grf_sim - grf_exp) ** 2 / grf_var

    return jnp.mean(error)
