import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.constraints.dynamics import calc_forces
from biosym.objectives.base_objective import BaseObjective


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
            GRF tracking options, including ``grfs``, shared ``tracking_data``,
            ``2d``, and optional ``foot_bodies`` for summing forces on each foot.
        """
        self.model = model
        self.settings = settings
        self.n_nodes = self.settings["nnodes"]

        tracking_data = kwargs.get("tracking_data")
        selected_grfs = kwargs.get("grfs")
        if selected_grfs is not None:
            selected_grfs = [str(name) for name in selected_grfs]
            if not selected_grfs:
                raise ValueError("track_grf requires a non-empty 'grfs' list.")

        if tracking_data is None:
            raise ValueError(
                "track_grf requires the shared collocation.tracking_data configuration."
            )
        if selected_grfs is None:
            raise ValueError("track_grf requires a non-empty 'grfs' list.")

        tracking = tracking_data.extract_data("GRF", selected_grfs)
        grf_mean = np.column_stack(tracking.variables["mean"])
        grf_var = np.column_stack(tracking.variables["var"])

        # number of rows (time points) must match n_nodes
        if grf_mean.shape[0] != int(self.n_nodes):
            raise ValueError(
                f"Tracking data length mismatch: objective n_nodes={self.n_nodes} "
                f"but GRF tracking data has {grf_mean.shape[0]} samples."
            )
        if grf_mean.shape != grf_var.shape:
            raise ValueError("GRF mean and variance arrays must have matching shapes.")

        # If 2D mode is enabled, set the experimental Z-force to zero
        is_2d = bool(kwargs.get("2d", False))
        if is_2d:
            z_indices = [
                index
                for index, name in enumerate(selected_grfs)
                if name.lower().endswith("_vz")
            ]
            grf_mean[:, z_indices] = 0.0
            grf_var[:, z_indices] = 1e-4

        self.grf_groups = tracking_data.model_grf_groups(
            selected_grfs,
            self.model.ext_forces.names,
            foot_bodies=kwargs.get("foot_bodies"),
        )

        self.n_grfs = len(self.grf_groups)
        self.norm_factor = self.n_nodes * self.n_grfs
        variance_floor = float(kwargs.get("grf_variance_floor", kwargs.get("variance_floor", 1e-3)))
        self.grf_exp = jnp.asarray(grf_mean)
        self.grf_var = jnp.maximum(jnp.asarray(grf_var), variance_floor) + 1e-8

        # attach arrays into a settings dict passed to objfun so signature matches others
        self.obj_settings = {
            "grf_exp": self.grf_exp,
            "grf_var": self.grf_var,
            "constants": self.model.default_constants,
        }

    def _get_info(self):
        # Provide info used by objfun and gradient builder
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Objective term for tracking GRFs against experimental data.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "n_nodes": self.n_nodes,
            "n_grfs": self.n_grfs,
            "grf_groups": self.grf_groups,
            "norm_factor": self.norm_factor,
        }

    def get_objfun(self):
        """Return the objective function."""
        fun = partial(
            objfun,
            model=self.model,
            settings=self.obj_settings,
            info=self._get_info(),
        )
        return jax.jit(fun)

    def get_gradient(self):
        """Return the gradient of the objective function."""
        fun = partial(
            objfun,
            model=self.model,
            settings=self.obj_settings,
            info=self._get_info(),
        )
        # argnums: 0=states, 1=globals_, so differentiate w.r.t. states and globals
        return jax.jit(jax.grad(fun, argnums=[0, 1]))


def objfun(states, globals_, model, settings, info):
    """
    Compute variance-weighted error for selected ground reaction forces.

    Parameters
    ----------
    states : States
        Batched optimization states. Contact forces are derived per node.
    globals_ : Globals
        Global optimization variables, unused by this objective.
    model : Model
        Model providing contact and actuator functions.
    settings : dict
        Experimental force means, variances, and fixed model constants.
    info : dict
        Number of tracking nodes and model force groups in selection order.

    Returns
    -------
    jax.Array
        Scalar mean squared force error divided by experimental variance.
    """

    # read expected values from settings passed in
    grf_exp = settings["grf_exp"]
    grf_var = settings["grf_var"]

    # Derive contact forces from the current optimization states.
    filled = jax.vmap(calc_forces, in_axes=(0, None, None))(
        states[: info["n_nodes"]], model, settings["constants"]
    )
    grf_sim = jnp.stack(
        [filled.ext_forces[:, jnp.asarray(group)].sum(axis=1) for group in info["grf_groups"]],
        axis=1,
    )

    # Weighted squared error
    error = (grf_sim - grf_exp) ** 2 / grf_var

    return jnp.mean(error)
