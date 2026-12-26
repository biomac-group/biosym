"""
Marker Tracking Simulations in 2D
=================================

Tracking objectives compare a simulated movement with experimental measurements, here marker positions plus ground
reaction forces (GRF).
Before making that comparison, marker positions, ground reaction forces, and
joint angles need a common time grid, consistent units, and a coordinate frame
that matches the model.

This tutorial follows those measurements from their source files to the shared
``TrackingData`` object used by the tracking objectives. We load the bundled
walking trial, average half gait cycles, inspect the shared data table, and plot
their means and variation. Finally, we solve a walking optimization, animate
the tracked motion, and report the optimization runtime.

Run this example from the repository root with
``uv run python examples/advanced/02_tracking_simulation.py``. The executable
sections prepare and plot the data, then solve the standing and walking problems.
"""
# sphinx_gallery_thumbnail_number = 1

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from biosym.utils import TrackingData
from biosym.utils.paths import find_repo_root

# sphinx_gallery_start_ignore
# A gallery module docstring starts with a reStructuredText title.
# ruff: noqa: D205, D400
# sphinx_gallery_end_ignore
ROOT_DIR = Path(find_repo_root())
DATA_DIR = ROOT_DIR / "example_data"

###############################################################################
# Understand the three data sources
# ---------------------------------
#
# Each file describes a different part of the same experimental trial:
#
# * ``marker_data.trc`` contains marker positions. A marker such as ``CLAV``
#   contributes three scalar channels: ``CLAV_X``, ``CLAV_Y``, and ``CLAV_Z``.
# * ``grf_data.mot`` contains force-plate measurements. Tracking uses the force
#   channels ending in ``_vx``, ``_vy``, and ``_vz``, in newtons.
# * ``ik_data.mot`` contains inverse-kinematics coordinates. Angular coordinates
#   are stored in radians; pelvis translations such as ``pelvis_tx`` are in
#   metres. The bundled IK file declares that its values are already in radians.
#
# The TRC reader converts recognized length units to metres. Source timestamps
# align the marker and IK windows with the force measurements during gait-cycle
# segmentation, so the files can have different numbers of samples.
#
# ``from_config`` accepts paths or already-loaded pandas DataFrames. Here we
# use paths so that the complete loading step is visible. A source can be
# omitted when its measurements are not needed by the objectives.

source_files = {
    "trc_file": DATA_DIR / "marker_data.trc",
    "grf_file": DATA_DIR / "grf_data.mot",
    "ik_file": DATA_DIR / "ik_data.mot",
}
for source, path in source_files.items():
    print(f"{source}: {path.name}")

###############################################################################
# Choose segmentation and coordinate frames
# -----------------------------------------
#
# Setting ``segment_gait_cycle=True`` uses vertical GRFs to detect heel strikes.
# ``gait_cycle='half'`` selects windows from a right heel strike to the next left
# heel strike. ``'full'`` uses consecutive right heel strikes. Half-cycle
# segmentation keeps the measured left and right channels in their original
# roles; it does not mirror one side onto the other.
#
# The force-channel names below identify the right and left vertical GRFs in
# these files. Change them when using a dataset with different channel names.
# Segmentation requires GRF data. With segmentation disabled, preprocessing
# instead resamples the complete trial.
#
# The internal tracking frame follows the ground slope. For ``slope_deg=10.0``,
# for example, sources declared ``'global'`` are rotated into that frame.
# Marker XY positions, GRF XY vectors, and IK pelvis translations are rotated;
# angular coordinates keep their values. Declare an input ``'slope_aligned'``
# when that rotation has already been applied. Here the slope is zero.
#
# ``treadmill_speed`` optionally adds forward progress to marker X trajectories:
# speed multiplied by the segment duration. It leaves the IK pelvis translation
# unchanged. Omit this option for data that already contains the desired forward
# progression.

raw_tracking = TrackingData.from_config(
    **source_files,
    segment_gait_cycle=True,
    gait_cycle="half",
    grf_channel_right="ground_force_vy",
    grf_channel_left="1_ground_force_vy",
    slope_deg=0.0,
    marker_frame="global",
    grf_frame="global",
    ik_frame="global",
    treadmill_speed=1.3,
)
print("Loaded scalar signals:", raw_tracking.n_variables)

###############################################################################
# Preprocess onto a common time grid
# ----------------------------------
#
# ``preprocess`` returns a new container. It interpolates missing signal values,
# applies the frame conversion, selects gait windows, and resamples each window
# to ``n_nodes`` points. A channel with more than 30 percent missing values
# raises an error before interpolation.
#
# At each normalized point it computes the mean and population variance across
# segments. With segmentation disabled there is only one resampled trajectory,
# so the variance is zero. Choose the same number of points as the collocation
# nodes when preparing data for an optimization.

n_nodes = 100
tracking = raw_tracking.preprocess(n_nodes=n_nodes)

print("Samples per processed trajectory:", tracking.n_samples)
print("Signal types:", tracking.variables["type"].value_counts().to_dict())
print("Detected half cycles:", len(tracking.cycle_segments))
print("First three GRF index windows:", tracking.cycle_segments[:3])
print(f"Mean half-cycle duration: {tracking.cycle_duration:.3f} s")

###############################################################################
# Inspect the shared variables table
# ----------------------------------
#
# ``tracking.variables`` is a pandas table with one row per scalar signal.
# ``type`` identifies the measurement family: ``marker``, ``GRF``, or ``angle``.
# The ``angle`` family also contains translational IK coordinates. ``name``
# identifies the marker or coordinate, while ``source_name`` identifies the
# full source channel, including a marker's axis.
#
# Each row stores a ``mean`` array and a ``var`` array with ``n_nodes`` entries.
# ``unit`` describes the mean; the variance has that unit squared. Marker rows
# also carry an axis direction. Segmented data includes a ``time`` row spanning
# zero to the mean segment duration in seconds.

columns = ["type", "name", "source_name", "unit"]
print(tracking.variables.loc[:, columns].head(9).to_string(index=False))

time = tracking.extract_data("time").variables.iloc[0]["mean"]
print("Processed time range (s):", (time[0], time[-1]))

knee = tracking.extract_data("angle", ["knee_angle_r"]).variables.iloc[0]
print("Knee mean shape:", knee["mean"].shape)
print("First three knee angles (rad):", np.round(knee["mean"][:3], 4))
print("First three knee variances (rad squared):", np.round(knee["var"][:3], 4))

###############################################################################
# How TrackingData works
# ----------------------
#
# ``TrackingData`` stores experimental signals and their preprocessing settings
# in one object. ``from_config`` loads the sources into the ``variables`` table.
# Each row represents one scalar signal and contains its values, variance, unit,
# and source name. A marker occupies three rows, one for each axis.
#
# In the raw object, ``mean`` holds the measured samples and ``var`` is zero.
# ``preprocess`` creates a new object on a common normalized grid and calculates
# means and variances across the selected segments.
# Here, ``raw_tracking`` retains the source measurements, while ``tracking``
# holds the resampled means and variances used for plotting and tracking.
#
# ``Collocation`` builds one processed object from its ``tracking_data``
# configuration. The tracking objectives use ``extract_data`` to retrieve
# measurements from this shared object and compare them with model outputs.

###############################################################################
# Plot the mean and variation of each source
# ------------------------------------------
#
# Plotting the processed signals helps check their scale and timing before
# solving a tracking problem. Below, the line shows the average half cycle and
# the shaded region shows one standard deviation across segments. The standard
# deviation is the square root of the stored variance.
#
# We use a vertical marker coordinate, the right vertical force, and a knee
# angle to show one signal from each source. The horizontal axis is normalized
# half-cycle progress. Sphinx-Gallery captures this figure for the tutorial page.

phase = np.linspace(0.0, 100.0, n_nodes)
signals = [
    ("marker", "CLAV", "CLAV_Y", "Marker height"),
    ("GRF", "ground_force_vy", "ground_force_vy", "Right vertical GRF"),
    ("angle", "knee_angle_r", "knee_angle_r", "Right knee angle"),
]
fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, layout="constrained")
for ax, (data_type, name, channel, title) in zip(axes, signals):
    selected = tracking.extract_data(data_type, [name]).variables
    row = selected.loc[selected["source_name"] == channel].iloc[0]
    mean = row["mean"]
    std = np.sqrt(row["var"])
    ax.plot(phase, mean, label="Mean")
    ax.fill_between(phase, mean - std, mean + std, alpha=0.25, label="Mean +/- 1 SD")
    ax.set(title=title, ylabel=row["unit"])
    ax.grid(alpha=0.25)
axes[0].legend(loc="best")
axes[-1].set_xlabel("Half-cycle progress (%)")
plt.show()

###############################################################################
# Match experimental forces to model outputs
# ------------------------------------------
#
# Experimental force-channel names and model output names use different
# conventions. ``model_grf_indices`` maps the selected experimental channels
# onto a model's force vector using the configured left/right GRF families and
# each channel's axis. The returned indices follow the experimental selection
# order, even when the model stores the left foot first.
#
# Here we supply a representative list of model force names directly. For a
# loaded model, use ``model.ext_forces.names`` for this list.

model_force_names = [
    "f_foot_l_x",
    "f_foot_l_y",
    "f_foot_l_z",
    "f_foot_r_x",
    "f_foot_r_y",
    "f_foot_r_z",
]
grf_names = ["ground_force_vy", "1_ground_force_vx", "ground_force_vx"]
indices = tracking.model_grf_indices(grf_names, model_force_names)
print("Experimental order:", grf_names)
print("Model indices:", indices)
print("Mapped model forces:", [model_force_names[index] for index in indices])

###############################################################################
# Diagnose a missing channel
# --------------------------
#
# A misspelled or unavailable channel raises ``ValueError`` during selection.
# Inspect the available names to update a selection when switching datasets.
# The same validation occurs when a tracking objective requests its channels.

try:
    tracking.extract_data("marker", ["UNKNOWN_MARKER"])
except ValueError as error:
    print(error)
print("Available markers:", tracking.extract_data("marker").variables["name"].unique().tolist())

###############################################################################
# Connect the data to a tracking optimization
# -------------------------------------------
#
# The same source paths and preprocessing options belong under
# ``collocation.tracking_data`` in a walking YAML file. The ``track_markers``,
# ``track_grf``, and ``track_angles`` entries belong under
# ``collocation.objectives``. Each objective's arguments choose the channels
# to compare and its weight controls its contribution to the objective.
#
# ``Collocation`` loads this shared configuration once, preprocesses the data
# to the configured number of nodes, and passes the resulting container to the
# three tracking objectives. The following output shows those sections from
# ``tests/collocation/walking2d_tracking.yaml``; the other solver settings remain
# in that file. Its model includes the markers requested by the objectives.

walking_yaml = ROOT_DIR / "tests" / "collocation" / "walking2d_tracking.yaml"
config = yaml.safe_load(walking_yaml.read_text())["collocation"]
tracking_config = {
    "collocation": {
        "tracking_data": config["tracking_data"],
        "objectives": [
            objective
            for objective in config["objectives"]
            if objective["name"] in ("track_markers", "track_grf", "track_angles")
        ],
    }
}
print(yaml.safe_dump(tracking_config, sort_keys=False))

###############################################################################
# Optional iteration logging and Dash dashboard
# ---------------------------------------------
#
# Logging helps inspect how the tracking objectives and constraint violations
# evolve during optimization. Configure it under ``collocation.settings``,
# alongside the model, node count, and solver tolerances. The tracking YAML used
# above already includes these optional settings:
#
# .. code-block:: yaml
#
#    collocation:
#      settings:
#        enable_logging: true
#        iteration_log_interval: 5
#        launch_dashboard: true
#        dashboard_port: 8050
#
# * ``enable_logging`` attaches the iteration logger. Its default is ``false``.
# * ``iteration_log_interval`` is a positive integer. The logger records
#   iteration zero and then every N iterations; the default is ``100``.
#   Smaller intervals give more frequent updates and evaluate the objective
#   terms and constraints more often.
# * ``launch_dashboard`` starts the Dash server when logging is enabled.
#   Its default is ``true``. Set it to ``false`` to retain the iteration history
#   without starting a dashboard, for example on a compute server.
# * ``dashboard_port`` chooses the local server port; the default is ``8050``.
#   Choose an unused port and open ``http://localhost:8050`` in your browser,
#   replacing the port in the URL when needed.
#
# To install the optional dashboard dependencies in a repository checkout, run:
#
# .. code-block:: bash
#
#    uv sync --extra dashboard
#
# ``Collocation`` starts the dashboard during problem construction, and the
# plots update as IPOPT runs. They show weighted objective terms and their total,
# together with the sum of absolute weighted residuals for each constraint.
# The dashboard supports both linear and logarithmic scales.
#
# For logging without Dash, use ``enable_logging: true`` together with
# ``launch_dashboard: false``; the dashboard dependency extra is then optional.
# Set ``enable_logging: false`` to turn off logging altogether.
#
# The Dash app runs alongside the local Python optimization and stops when that
# Python process exits. The published GitLab Pages tutorial contains the YAML
# example and its explanation. Below we keep logging enabled and disable the
# dashboard so the example also runs during a headless documentation build.
# The solution animation is created separately after solving.

###############################################################################
# Run a standing and walking optimization
# ---------------------------------------
#
# The walking YAML initializes from a saved standing solution. Generate that
# solution with the matching model in ``tests/collocation/standing2d.yaml``
# first, then construct the walking problem using the configuration loaded
# above. Both solves run without visualization so playback does not contribute
# to their measured runtimes. The walking problem reuses the standing model.
# Set ``launch_dashboard`` back to ``True`` to inspect the live iteration plots.
# We save this example's solutions under ``examples/_results/tracking`` and
# point the walking initial guess at the standing solution written there.

from biosym.ocp.collocation import Collocation

# sphinx_gallery_start_ignore
# Sphinx-Gallery changes the working directory before each code block; the
# paths inside the YAML configurations are relative to the repository root.
# sphinx_gallery_end_ignore
os.chdir(ROOT_DIR)
results_dir = ROOT_DIR / "examples" / "_results" / "tracking"
standing = Collocation(str(ROOT_DIR / "tests" / "collocation" / "standing2d.yaml"))
standing.settings["settings"]["output"]["file"] = str(results_dir / "standing2d.pkl")
standing_solution = standing.solve(visualize=False)

config["settings"]["launch_dashboard"] = False
config["settings"]["output"]["file"] = str(results_dir / "walking_tracking.pkl")
config["initial_guess"]["file"] = str(results_dir / "standing2d.pkl")
walking = Collocation(standing.model, config)
walking_solution = walking.solve(visualize=False)

###############################################################################
# Inspect the optimization history
# --------------------------------
#
# With logging enabled, inspect the recorded values after solving and optionally
# export them to CSV. The logger keeps this history in memory until it is saved:
#
# .. code-block:: python
#
#    history.to_csv("walking_iterations.csv", index=False)
#
# Both YAML files currently use the same gait model. Keep their models
# compatible when changing actuators or contact models, because the saved
# standing state must have the same structure as the walking state. The model
# must also include the markers requested by ``track_markers``. Output
# locations, solver tolerances, and optimization bounds are configured in the
# YAML files alongside the tracking options.

history = walking.iteration_logger.get_dataframe()
print(history.tail())

###############################################################################
# Animate the tracked walking motion
# -----------------------------------
#
# The stick figure shows the optimized half gait cycle at quarter speed, with
# simulated markers in red and experimental markers in green. Passing the
# walking problem lets the visualizer retrieve its shared tracking data.
# Keeping the animation object allows Sphinx-Gallery to embed a video directly
# in this page.

from biosym.results import stickfigure

walking_animation = stickfigure.plot_stick_figure(
    walking.model,
    (walking_solution.states, walking_solution.globals),
    problem=walking,
    notebook=None,
    show=False,
    playback_speed=0.25,
)

###############################################################################
# Optimization runtime
# ---------------------
#
# ``wall_time_solve`` records the elapsed wall-clock time inside IPOPT for each
# solve, including any JAX compilation triggered there. The total below adds
# the standing and walking solve times; data preparation, model loading,
# problem setup, plotting, and animation rendering are excluded.

standing_runtime = standing_solution.info["wall_time_solve"]
walking_runtime = walking_solution.info["wall_time_solve"]
print(f"Standing optimization runtime: {standing_runtime:.2f} s")
print(f"Walking optimization runtime: {walking_runtime:.2f} s")
print(f"Total optimization runtime: {standing_runtime + walking_runtime:.2f} s")
plt.show()
