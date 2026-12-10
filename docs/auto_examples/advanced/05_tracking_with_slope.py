"""
Tracking Uphill Walking in 2D
=============================

Track lower-body markers, joint angles, and ground reaction forces while satisfying the equations of motion.
Direct collocation splits the motion into time points called nodes and optimizes them together.
This example uses participant 2, trial 3, from MRI gait: treadmill walking at 1.3 m/s
on a +4.57 degree slope (8% grade).
"""

# sphinx_gallery_start_ignore
# Sphinx-Gallery examples use reStructuredText titles and run as scripts.
# ruff: noqa: D205, D400, INP001
# sphinx_gallery_end_ignore

import os
import pickle
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt

from biosym.model.model import BiosymModel
from biosym.ocp import collocation
from biosym.ocp.objfun import ObjectiveFunction
from biosym.results import stickfigure
from biosym.utils.paths import find_repo_root

# Data: Gambietz et al., https://doi.org/10.5281/zenodo.15791380 (CC BY 4.0).
ROOT = Path(find_repo_root())
RUN_SOLVES = (__name__ == "__main__" and "__file__" in globals()) or os.environ.get("BIOSYM_EXAMPLE_FULL") == "1"

os.chdir(ROOT)
model = BiosymModel("examples/models/2d_uphill/mri_gait2d.yaml")
print(model.coordinates.n, "coordinates")

###############################################################################
# Collocation setup
# -----------------
#
# Each YAML file describes one optimization problem:
#
# * ``settings`` selects the model, number of nodes, solver options, and output.
# * ``tracking_data`` selects experimental files, source frames, and cycle segmentation.
# * ``objectives`` sets tracking, muscle effort, and movement smoothness weights.
# * ``constraints`` defines the equations of motion and walking periodicity.
# * ``initial_guess`` selects a starting pose or the saved standing solution.
# * ``bounds`` sets coordinate limits, duration, and walking speed.
#
# The YAML listings below show the actual objective weights and solver settings.

###############################################################################
# Solve standing
# --------------
#
# Standing uses level ground and supplies the initial state for both walking
# problems. The result is saved to ``examples/_results/tracking_slope/standing.pkl``.
#
# IPOPT prints one line per iteration. ``objective`` is the cost, and ``inf_pr``
# is the constraint violation. ``Optimal Solution Found`` indicates convergence.
# Walking can take several minutes.
#
# Run model loading and standing again after changing the model. The walking
# YAML files load the saved standing result and repeat it across their grids.
# The settings below come directly from the standing YAML file.

print((ROOT / "examples/standing2d_slope.yaml").read_text())

###############################################################################
# Set ``RUN_SOLVES = True`` in the generated notebook's setup cell to run these
# solve blocks. The documentation and the notebook otherwise use saved results.

if RUN_SOLVES:
    os.chdir(ROOT)
    standing = collocation.Collocation(model, "examples/standing2d_slope.yaml")
    standing_solution = standing.solve(visualize=False)
    print("Standing IPOPT status:", standing_solution.info["status"])

###############################################################################
# Describe the slope
# ------------------
#
# ``slope_deg: 4.57`` defines an uphill surface. Positive slopes describe uphill
# walking, and negative slopes describe downhill walking. In the slope-aligned
# model frame, X points uphill and Y points normal to the treadmill.
#
# Each source frame is selected explicitly with ``marker_frame``, ``grf_frame``,
# and ``ik_frame``. These files use laboratory coordinates, so all three settings
# are ``global``. Collocation rotates gravity into the slope frame for either
# source-frame choice.

print((ROOT / "examples/walking2d_tracking_slope.yaml").read_text())

###############################################################################
# Segment full and half gait cycles
# ---------------------------------
#
# ``segment_gait_cycle: true`` detects heel strikes from the right and left
# vertical GRF channels. BioSym resamples the selected windows and averages
# them for tracking.
#
# * Full cycle: right heel strike to the next right heel strike, ``nnodes: 51``,
#   ``gait_cycle: full``, and periodicity ``symmetry: false``.
# * Half cycle: right heel strike to the next left heel strike, ``nnodes: 26``,
#   ``gait_cycle: half``, and periodicity ``symmetry: true``.
#

if RUN_SOLVES:
    os.chdir(ROOT)
    full_walking = collocation.Collocation(model, "examples/walking2d_tracking_slope.yaml")
    full_solution = full_walking.solve(visualize=False)
    print("Full-cycle IPOPT status:", full_solution.info["status"])

###############################################################################
# Half gait cycle
# ---------------
#
# The half-cycle YAML selects 26 nodes, symmetric periodicity, and a half-cycle
# duration bound. It saves the result to ``tracking_slope/walking_half.pkl``.

print((ROOT / "examples/walking2d_tracking_slope_half.yaml").read_text())

###############################################################################
# Constructing a problem from its YAML file loads a fresh configuration each
# time. All solver options, including the full-cycle scaling option, stay in YAML.

if RUN_SOLVES:
    os.chdir(ROOT)
    half_walking = collocation.Collocation(model, "examples/walking2d_tracking_slope_half.yaml")
    half_solution = half_walking.solve(visualize=False)
    print("Half-cycle IPOPT status:", half_solution.info["status"])

###############################################################################
# Load saved results
# ------------------
#
# Each result file contains the solution ``(states, globals)``, solver
# information, and settings. The solve sections create the walking result files.
# The generated notebook loads the saved results when ``RUN_SOLVES`` is false.
# Reload the model and rerun standing and walking after changing the XML frame
# or marker set. Previous result files use the previous model coordinates.
#
# IPOPT status 0 indicates convergence. Status 1 indicates convergence to
# acceptable tolerances. Other statuses identify an unfinished solver iterate.

os.chdir(ROOT)
with (ROOT / "examples/_results/tracking_slope/walking_full.pkl").open("rb") as file:
    (full_states, full_globals), full_info, full_settings = pickle.load(file)

with (ROOT / "examples/_results/tracking_slope/walking_half.pkl").open("rb") as file:
    (half_states, half_globals), half_info, half_settings = pickle.load(file)

print("Full-cycle duration [s]:", float(full_globals.dur), "IPOPT status:", full_info["status"])
print("Half-cycle duration [s]:", float(half_globals.dur), "IPOPT status:", half_info["status"])

# Prepare independent models with the saved tracking targets and slope.
full_animation_model = deepcopy(model)
ObjectiveFunction(full_animation_model, deepcopy(full_settings))
half_animation_model = deepcopy(model)
ObjectiveFunction(half_animation_model, deepcopy(half_settings))

###############################################################################
# Animate walking on the slope
# ----------------------------

full_animation = stickfigure.plot_stick_figure(
    full_animation_model,
    (full_states, full_globals),
    playback_speed=0.5,
    title="P02 uphill walking: Full gait cycle",
    show=False,
)
half_animation = stickfigure.plot_stick_figure(
    half_animation_model,
    (half_states, half_globals),
    playback_speed=0.5,
    title="P02 uphill walking: Half gait cycle",
    show=False,
)
plt.show()
