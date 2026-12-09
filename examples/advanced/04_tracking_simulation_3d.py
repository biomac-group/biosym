"""
Marker Tracking Simulations in 3D
=================================

Track the walking trial from :ref:`sphx_glr_auto_examples_advanced_02_tracking_simulation.py`
with the 3D SIPP muscle model. The same marker, GRF, and IK files supply the measurements.
The 2D tutorial explains loading, preprocessing, and the shared ``TrackingData`` container.

This example solves a symmetric half stride at 1.3 m/s. Run it from the repository root with
``uv run python examples/advanced/04_tracking_simulation_3d.py``.
The standing solution shipped with the repository supplies the initial guess.
"""

import os
from pathlib import Path

from biosym.ocp.collocation import Collocation
from biosym.utils.paths import find_repo_root

ROOT = Path(find_repo_root())

###############################################################################
# Configure 3D tracking
# ----------------------
#
# ``examples/walking3d_tracking.yaml`` selects the 3D model and uses ``2d: false``
# for marker and GRF tracking. All three marker axes and all six bilateral force
# components contribute to the objective. Each foot's model force is the sum of
# its calcaneus and toe forces.
#
# Angle tracking uses the six sagittal hip, knee, and ankle coordinates. The
# IK lumbar column is a constant zero reference and is excluded. The other
# model coordinates are also excluded from angle tracking. Their
# motion is determined by the marker measurements, dynamics, and other objective
# terms. The half-stride boundary swaps left and right and reverses the specified
# frontal and transverse coordinates.
#
# ``Collocation`` loads and preprocesses the three data sources once from the
# YAML configuration. Constructing and solving the problem requires two calls:
#
# .. code-block:: python
#
#    walking = Collocation("examples/walking3d_tracking.yaml")
#    solution = walking.solve(visualize=False)

###############################################################################
# Solve and view in the browser
# -----------------------------
#
# Running this script starts the optimization. Documentation builds skip the
# solve unless ``BIOSYM_EXAMPLE_FULL=1`` is set. ``walking.view`` opens the 3D
# browser viewer with the model meshes, muscles, contact spheres, and force
# vectors. A corner panel compares simulated and experimental hip, knee, and
# ankle angles in degrees over the complete gait cycle. Each plot's dropdown
# selects any model coordinate, including the opposite leg, trunk, and arms.
# Pass ``joint_angles=["lumbar_extension", "arm_flex_r"]`` to ``walking.view``
# to choose other initial plots. Translations are displayed in metres.
# The curves stay fixed during playback. Unsegmented trials use time in seconds.
# Use the Speed slider to adjust playback, and press Ctrl+C in the
# terminal to stop the viewer. The printed runtime covers the IPOPT solve.
#
# To view a saved result directly, run this command from the repository root:
#
# .. code-block:: bash
#
#    uv run biosym-view examples/_results/tracking/walking_3d_tracking.pkl
#
# The bundled walking result is a saved last iterate. IPOPT stopped at its
# iteration limit (status ``-1``, ``Maximum number of iterations exceeded``).
# That solve took 3817 seconds, approximately 64 minutes. Inspect the printed
# solver status when running a new solve: status ``0`` indicates convergence,
# and status ``1`` indicates convergence to acceptable tolerances.

# Sphinx-Gallery executes examples as __main__ without defining __file__.
if (__name__ == "__main__" and "__file__" in globals()) or os.environ.get("BIOSYM_EXAMPLE_FULL") == "1":
    # Sphinx-Gallery changes the working directory between code blocks.
    os.chdir(ROOT)
    print("Preparing the 3D tracking problem...", flush=True)
    walking = Collocation(str(ROOT / "examples" / "walking3d_tracking.yaml"))
    solution = walking.solve(visualize=False)
    print(f"3D tracking optimization runtime: {solution.info['wall_time_solve']:.2f} s")
    print(f"3D tracking IPOPT status: {solution.info['status']}")
    walking.view(solution, cycles=2)
