import os
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from biosym.objectives.base_objective import BaseObjective
from biosym.objectives.tracking_utils import (
    build_marker_axis_arrays,
    get_slope_deg,
    get_tracking_duration,
    get_treadmill_speed,
    load_marker_tracking_data,
    split_mean_var_columns,
    validate_tracking_length,
)
from biosym.ocp.utils import get_row_FK


def _get_grf_file_from_tracking_objectives(settings):
    for objective in settings.get("objectives", []):
        if objective.get("name") not in ("track_grf", "track_angles"):
            continue
        args = objective.get("args") or {}
        grf_file = args.get("grf_file")
        if grf_file is not None:
            return grf_file
    return None


class Objective(BaseObjective):
    """
    Objective term for tracking experimental marker positions.
    """

    def __init__(self, model, settings, **kwargs):
        """
        Initialize the objective with experimental marker position data.

        Parameters
        ----------
        model : biosym model
            Model object containing parsed marker names and forward-kinematics
            callables.
        settings : dict
            Objective settings. Must include ``nnodes`` and may include an
            optional shared ``treadmill_speed``.
        **kwargs
            Marker tracking options, including ``trc_file``,
            ``segment_gait_cycle``, ``gait_cycle``, optional
            ``treadmill_speed``, ``slope`` or ``slope_deg``, optional
            ``grf_file`` for heel-strike segmentation, required ``markers``,
            optional ``marker_variance_floor``, and ``2d``. When gait-cycle
            segmentation is enabled and ``grf_file`` is omitted here, the GRF
            file is taken from another tracking objective when available.
        """
        self.model = model
        self.settings = settings
        self.markers = [f"{n}" for n in self.model.markers_parsed.get("base_names", [])]
        self.n_nodes = self.settings["nnodes"]

        eps = 1e-8  # avoid division by zero

        # If YAML has `2d: true`, treat Z as zero in expected data
        self.movement_2d = bool(kwargs.get("2d", True))

        treadmill_speed = get_treadmill_speed(self.settings, kwargs)
        slope_deg = get_slope_deg(kwargs)
        tracking_duration = get_tracking_duration(self.settings, kwargs)
        marker_kwargs = dict(kwargs)
        shared_grf_file = _get_grf_file_from_tracking_objectives(self.settings)
        if marker_kwargs.get("segment_gait_cycle", False) and marker_kwargs.get("grf_file") is None:
            marker_kwargs["grf_file"] = shared_grf_file

        gait_marker_pos = load_marker_tracking_data(
            marker_kwargs,
            self.n_nodes,
            treadmill_speed,
            slope_deg,
            force_2d=self.movement_2d,
            duration=tracking_duration,
        )

        markers_mean_df, markers_var_df = split_mean_var_columns(gait_marker_pos)

        # Validate length
        validate_tracking_length(markers_mean_df, self.n_nodes, "marker")

        # Build base marker names in model order, strip 'marker_' prefix
        base_names = [n.replace("marker_", "") for n in self.markers]
        n_nodes = int(self.n_nodes)

        yaml_markers = kwargs.get("markers")
        if not yaml_markers:
            raise ValueError("track_markers requires a non-empty 'markers' list in the objective args.")

        tracked_markers = [str(marker) for marker in yaml_markers]
        missing_model_markers = [marker for marker in tracked_markers if marker not in base_names]
        if missing_model_markers:
            raise ValueError(
                f"Markers specified in YAML are missing from the model: {missing_model_markers}"
            )

        required_axes = ("X", "Y") if self.movement_2d else ("X", "Y", "Z")
        missing_data_markers = [
            marker
            for marker in tracked_markers
            if any(f"{marker}_{ax}_mean" not in markers_mean_df.columns for ax in required_axes)
        ]
        if missing_data_markers:
            raise ValueError(
                f"Markers specified in YAML are missing from marker tracking data: {missing_data_markers}"
            )

        marker_axis_map = {marker: set(required_axes) for marker in tracked_markers}

        tracked_marker_indices = jnp.array([base_names.index(m) for m in tracked_markers])
        markers_exp, markers_var, axis_masks = build_marker_axis_arrays(
            markers_mean_df,
            markers_var_df,
            tracked_markers,
            marker_axis_map,
            n_nodes,
            self.movement_2d,
        )

        variance_floor = float(kwargs.get("marker_variance_floor", kwargs.get("variance_floor", 1e-4)))
        self.markers_exp = markers_exp
        self.markers_var = jnp.maximum(markers_var, variance_floor) + eps

        # Number of markers is now the count of those actually being tracked
        self.n_markers = len(tracked_markers)
        self.tracked_markers = tracked_markers
        self.norm_factor = self.n_nodes * self.n_markers

        # Settings passed to objfun
        self.obj_settings = {
            "markers_exp": self.markers_exp,
            "markers_var": self.markers_var,
            "force_2d": self.movement_2d,
            "eps": eps,
            "fk_marker": self.model.run.get("FK_marker"),
            "default_constants": self.model.default_constants,
            "n_markers_total": len(base_names),
            "tracked_markers": tracked_markers,
            "tracked_marker_indices": tracked_marker_indices,
            "n_markers": self.n_markers,
            "axis_mask_X": axis_masks["X"],
            "axis_mask_Y": axis_masks["Y"],
            "axis_mask_Z": axis_masks["Z"],
        }

    def _get_info(self):
        # Strip trailing '_mean' from column names to give cleaner marker labels
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Objective term for tracking markers against experimental data.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "n_nodes": self.n_nodes,
            "n_markers": self.n_markers,
            "tracked_markers": self.tracked_markers,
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
    Objective function: Track marker positions (X, Y, Z) vs experimental mean.
    """
    markers_exp = settings["markers_exp"]  # (N, 3*n_markers)
    markers_var = settings["markers_var"]  # (N, 3*n_markers)
    eps         = settings.get("eps", 1e-6)

    N = info["n_nodes"]
    n_markers = info["n_markers"]

    # Compute simulated marker positions via marker FK.
    fk_marker = settings.get("fk_marker", None)
    n_markers_total = settings.get("n_markers_total", n_markers)
    tracked_marker_indices = settings.get("tracked_marker_indices")
    default_constants = settings["default_constants"]

    def fk_step(i):
        # Extract a single-timepoint state; constants are fixed model defaults.
        single = get_row_FK(states_list, i)
        return fk_marker(single, default_constants)

    # Map FK over time points
    pos_all = lax.map(lambda i: fk_step(i), jnp.arange(N, dtype=jnp.int32))

    # All simulated marker positions from the model.
    markers_pos_all = pos_all[:, :n_markers_total, :]

    # Select only the markers that we are tracking against experimental data
    markers_pos = markers_pos_all[:, tracked_marker_indices, :]

    sim_X = markers_pos[:, :, 0]
    sim_Y = markers_pos[:, :, 1]
    # sim_Y -= jnp.mean(sim_Y)  # invariance to Y
    sim_Z = markers_pos[:, :, 2]

    exp_X = markers_exp[:, 0:n_markers]
    exp_Y = markers_exp[:, n_markers:2 * n_markers]
    # exp_Y -= jnp.mean(exp_Y)  # invariance to Y
    exp_Z = markers_exp[:, 2 * n_markers:3 * n_markers]

    var_X = markers_var[:, 0:n_markers]
    var_Y = markers_var[:, n_markers:2 * n_markers]
    var_Z = markers_var[:, 2 * n_markers:3 * n_markers]

    # Safe variance
    var_X = jnp.clip(jnp.where(jnp.isfinite(var_X), var_X, 1.0), eps, jnp.inf)
    var_Y = jnp.clip(jnp.where(jnp.isfinite(var_Y), var_Y, 1.0), eps, jnp.inf)
    var_Z = jnp.clip(jnp.where(jnp.isfinite(var_Z), var_Z, 1.0), eps, jnp.inf)

    # Weighted squared error per axis
    err_X = (sim_X - exp_X) ** 2  / var_X
    err_Y = (sim_Y - exp_Y) ** 2  / var_Y
    err_Z = (sim_Z - exp_Z) ** 2  / var_Z

    axis_mask_X = settings.get("axis_mask_X")
    axis_mask_Y = settings.get("axis_mask_Y")
    axis_mask_Z = settings.get("axis_mask_Z")
    if axis_mask_X is not None:
        err_X = err_X * axis_mask_X
    if axis_mask_Y is not None:
        err_Y = err_Y * axis_mask_Y
    if axis_mask_Z is not None:
        err_Z = err_Z * axis_mask_Z

    return jnp.mean(err_X) + jnp.mean(err_Y) + jnp.mean(err_Z)
