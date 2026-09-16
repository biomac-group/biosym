import os
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from biosym.objectives.base_objective import BaseObjective
from biosym.constraints.dynamics import _materialize


def _build_marker_arrays(tracking_data, names, n_nodes, force_2d):
    """
    Build per-axis marker expectation and variance arrays for the objective.

    Parameters
    ----------
    tracking_data : TrackingData
        Shared experimental tracking dataset.
    names : list[str]
        Base marker names to extract, in objective order.
    n_nodes : int
        Expected number of time samples for each tracked signal.
    force_2d : bool
        If True, disable the Z axis by substituting zero expected values and
        unit variances instead of requiring tracked Z coordinates.

    Returns
    -------
    tuple[jax.Array, jax.Array, dict[str, jax.Array]]
        Concatenated expected marker trajectories, concatenated variances, and
        per-axis masks indicating whether each axis is active.
    """
    tracking = tracking_data.extract_data("marker", names)
    if tracking.n_samples != int(n_nodes):
        raise ValueError(
            f"Tracking data length mismatch: objective n_nodes={n_nodes} "
            f"but marker tracking data has {tracking.n_samples} samples."
        )

    exp_blocks = []
    var_blocks = []
    axis_masks = {}
    for axis in ("X", "Y", "Z"):
        selected = not (force_2d and axis == "Z")
        exp_columns = []
        var_columns = []
        for name in names:
            rows = tracking.variables[
                tracking.variables["source_name"] == f"{name}_{axis}"
            ]
            if not selected:
                exp_columns.append(jnp.zeros((n_nodes,)))
                var_columns.append(jnp.ones((n_nodes,)))
            elif len(rows) != 1:
                raise ValueError(
                    f"Tracked marker axis '{name}_{axis}' is missing from tracking data."
                )
            else:
                row = rows.iloc[0]
                exp_columns.append(jnp.asarray(row["mean"]))
                var_columns.append(jnp.asarray(row["var"]))

        exp_blocks.append(jnp.stack(exp_columns, axis=1))
        var_blocks.append(jnp.stack(var_columns, axis=1))
        axis_masks[axis] = jnp.full((len(names),), float(selected))

    return (
        jnp.concatenate(exp_blocks, axis=1),
        jnp.concatenate(var_blocks, axis=1),
        axis_masks,
    )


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
            Marker tracking options, including shared ``tracking_data``, required
            ``markers``, optional ``marker_variance_floor``, and ``2d``.
        """
        self.model = model
        self.settings = settings
        self.markers = [f"{n}" for n in self.model.markers_parsed.get("base_names", [])]
        self.n_nodes = self.settings["nnodes"]

        eps = 1e-8  # avoid division by zero

        # If YAML has `2d: true`, treat Z as zero in expected data
        self.movement_2d = bool(kwargs.get("2d", True))

        yaml_markers = kwargs.get("markers")
        if not yaml_markers:
            raise ValueError("track_markers requires a non-empty 'markers' list in the objective args.")
        tracked_markers = [str(marker) for marker in yaml_markers]

        tracking_data = kwargs.get("tracking_data")
        if tracking_data is None:
            raise ValueError(
                "track_markers requires the shared collocation.tracking_data configuration."
            )

        # Build base marker names in model order, strip 'marker_' prefix
        base_names = [n.replace("marker_", "") for n in self.markers]
        n_nodes = int(self.n_nodes)

        missing_model_markers = [marker for marker in tracked_markers if marker not in base_names]
        if missing_model_markers:
            raise ValueError(
                f"Markers specified in YAML are missing from the model: {missing_model_markers}"
            )

        tracked_marker_indices = jnp.array([base_names.index(m) for m in tracked_markers])
        markers_exp, markers_var, axis_masks = _build_marker_arrays(
            tracking_data,
            tracked_markers,
            n_nodes,
            self.movement_2d,
        )

        variance_floor = float(kwargs.get("marker_variance_floor", kwargs.get("variance_floor", 1e-3)))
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
            "model": self.model,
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
        # argnums: 0=states, 1=globals_, so differentiate w.r.t. states and globals
        return jax.jit(jax.grad(fun, argnums=[0, 1]))

def objfun(states, globals_, settings, info):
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
        single = _materialize(states[i], settings["model"])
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
