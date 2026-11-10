"""
Standing in 3D
==============

This example solves a static standing pose of the 3D muscle model. The start of the solver comes from
:ref:`Initial Guess for 3D Standing Simulations <sphx_glr_auto_examples_simulations_3d_01_initial_guess_3d.py>`.
The solution is the start of the running problem in the next example.
"""
# sphinx_gallery_thumbnail_path = '_static/videos/standing_3d.png'
import os

import matplotlib.pyplot as plt

from biosym.ocp.collocation import Collocation
# sphinx_gallery_start_ignore
from biosym.ocp.utils.prior_guess import make_prior_guess
from biosym.ocp.utils.vectorize import states_dict_to_x
# sphinx_gallery_end_ignore
from biosym.results.summary import load_summary, plot_summary, save_summary, summarize_solution
from biosym.utils.paths import find_repo_root

ROOT = find_repo_root()
RESULTS = os.path.join(ROOT, "examples", "_results")

# %%
# Solve
# -----
# The solver starts from the pose of the initial-guess example. The standing problem is described by
# ``standing3d.yaml``. Solving it takes two lines:
#
# .. code-block:: python
#
#    standing = Collocation("examples/standing3d.yaml")
#    solution = standing.solve()
#
# The solve takes a few seconds. The page shows the stored result of an earlier run.

# sphinx_gallery_start_ignore
if os.environ.get("BIOSYM_EXAMPLE_FULL") == "1":
    os.chdir(ROOT)  # paths inside the YAML files are relative to the repository root
    standing = Collocation(os.path.join(ROOT, "examples", "standing3d.yaml"))
    guess = make_prior_guess(standing.model, standing.settings, standing.initial_guess_states, seed=1)
    standing.x0 = states_dict_to_x(guess["states"], None)
    save_summary(summarize_solution(standing, standing.solve()), os.path.join(RESULTS, "standing_3d_summary.pkl"))
# sphinx_gallery_end_ignore

# %%
# Result
# ------
# The joint angles, the force under each foot and the muscle activations.

summary = load_summary(os.path.join(RESULTS, "standing_3d_summary.pkl"))
if summary:
    plot_summary(summary, title="Standing")
    plt.show()

# %%
# Render
# ------
# The stored solution rendered with Blender. Now, each foot carries about half the body weight.
#
# .. image:: ../../_static/videos/standing_3d.png
#    :alt: The standing model rendered with muscles, contact spheres and foot force vectors
#    :width: 560px
#
# Blender is an optional dependency (``pip install biosym[render]``), so the page shows an image rendered beforehand
# (``docs/_scripts/make_example_videos.py standing_3d``). To render a solution yourself, build the model and pass the
# solution file of the run to ``biosym.results.render``:
#
# .. code-block:: python
#
#    from biosym.model.model import BiosymModel
#    from biosym.results import render
#
#    model = BiosymModel("docs/_models/sipp_runmad/sipp_runmad.yaml", compile_eom=False, fit_muscle_paths=False)
#    motion = render.prepare_motion(model, "examples/_results/standing_3d_solution.pkl", cycles=1)
#    render.render_motion(motion, "standing.png", still_frame=0, contact_spheres=True, muscles=True, force_vectors=True)
#
# The same arrows are in the interactive viewer (``ocp.view()``, switch "Force vectors"), and ``biosym-render`` has the
# flag ``--no-force-vectors``.
