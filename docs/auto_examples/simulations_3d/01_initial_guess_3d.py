"""
Initial Guess for 3D Standing Simulations
=========================================

A 3D muscle model has many coordinates and many muscles. A random start rarely leads to a good solution. This example
builds a start that looks human.

``make_prior_guess`` starts from random joint angles and random foot forces. It moves them to where a learned state
prior finds a standing state most likely, with all joint velocities fixed at zero. Then it places the model on the floor
so that the feet carry one body weight, and it brings every muscle into force equilibrium. The result is the start of
the standing problem in the next example. It takes a few seconds to about twenty seconds and needs no OCP solver.

The steps, in the order the code runs them (``biosym/ocp/utils/prior_guess.py``):

1. **Random start.** Draw the 23 joint angles of the prior uniformly between their bounds. Draw the four foot-force
   features (vertical and horizontal force of each foot, in body weights) from small ranges around half a body weight
   per foot. The seed of ``numpy.random.default_rng`` fixes all draws.
2. **Most likely standing state.** Minimise the negative log-likelihood of the learned state prior (BiomechPriorVAE,
   ``biosym.utils.state_prior``) over the joint angles and the four force features. The velocities are fixed at zero.
   The prior encodes the state, decodes the posterior mean and scores the reconstruction under the decoder variance.
   Nothing is sampled from the latent space. The optimiser is L-BFGS-B with JAX gradients, at most 500 iterations,
   and the angles and forces stay inside their bounds. The pelvis is not part of the prior and stays at zero.
3. **Place on the floor.** Change only the pelvis height ``pelvis_ty`` until the contact law of the model gives a total
   vertical force of one body weight. The force falls with height, so a scan from 0.3 m to 1.5 m in 1 cm steps finds
   the crossing and bisection refines it.
4. **Muscle equilibrium.** At this pose set every activation to 0.02. Find the fibre length of each muscle at which the
   series elastic force equals the contractile plus the parallel elastic force, with zero fibre velocity. This is a
   bisection per muscle on the normalised fibre length between 0.3 and 2.5.
5. **Contact states.** Fill the contact states of the model with the forces of the contact law at this pose.

The result is one node of ``States`` (angles, zero velocities, fibre lengths, activations and contact states) plus
diagnostics: the pelvis height, the force reached and the prior likelihood before and after step 2.
"""
# sphinx_gallery_thumbnail_path = '_static/videos/initial_guess_3d.png'
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from biosym.ocp.collocation import Collocation
from biosym.ocp.utils.prior_guess import make_prior_guess
from biosym.results.summary import plot_summary, summarize_states
from biosym.utils.paths import find_repo_root

ROOT = find_repo_root()

# %%
# Overview
# --------
# The figure shows the main steps of ``make_prior_guess``. 
#
# .. image:: ../../_static/figures/initial_guess_flowchart.svg
#    :alt: Flowchart of make_prior_guess
#    :width: 560px
#    :align: center

# sphinx_gallery_start_ignore
STEPS = [
    ("1  Randomly sample q and F", None, "#d9e8f5"),
    ("2  Likely state: minimise prior NLL,\nvelocities fixed to 0", "L-BFGS-B", "#d9e8f5"),
    ("3  Adjust pelvis height so that\nthe feet carry 1 BW", None, "#e3f1dc"),
    ("4  Equilibrate muscles", None, "#e3f1dc"),
]


def draw_flowchart():
    """
    Draw the steps of ``make_prior_guess`` as boxes with arrows, one below the other.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with a white background and dark bold text, readable on light and dark pages.
    """
    n, row, box_h, width = len(STEPS), 1.55, 1.15, 9.0
    top = n * row + 0.2
    fig, ax = plt.subplots(figsize=(7.4, 0.62 * n * 1.5 + 0.9), facecolor="white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, top)
    ax.axis("off")
    ink = "#1a1a1a"
    for i, (title, note, color) in enumerate(STEPS):
        y0 = top - (i + 1) * row + (row - box_h) - 0.1
        ax.add_patch(FancyBboxPatch((0.5, y0), width, box_h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=color, edgecolor=ink, linewidth=1.2))
        ax.text(5.0, y0 + box_h * (0.66 if note else 0.5), title, ha="center", va="center", fontsize=12,
                weight="bold", color=ink)
        if note:
            ax.text(5.0, y0 + box_h * 0.12, note, ha="center", va="center", fontsize=9, weight="bold", color="#555555")
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((5.0, y0 - 0.03), (5.0, y0 - (row - box_h) + 0.03), arrowstyle="-|>",
                                         mutation_scale=16, color=ink, linewidth=1.4))
    ax.text(5.0, 0.0, "blue: learned prior     green: model equations", fontsize=10, weight="bold", color=ink,
            va="center", ha="center")
    return fig


figure_dir = os.path.join(ROOT, "docs", "_static", "figures")
os.makedirs(figure_dir, exist_ok=True)
flowchart = draw_flowchart()
for extension in ("pdf", "svg"):
    flowchart.savefig(os.path.join(figure_dir, f"initial_guess_flowchart.{extension}"), bbox_inches="tight")
plt.close(flowchart)
# sphinx_gallery_end_ignore

# %%
# Build the guess
# ---------------
# The seed fixes the random start. Another seed gives another pose.

os.chdir(ROOT)  # paths inside the YAML files are relative to the repository root
standing = Collocation(os.path.join(ROOT, "examples", "standing3d.yaml"))
guess = make_prior_guess(standing.model, standing.settings, standing.initial_guess_states, seed=1)

# %%
# Look at it
# ----------
# The plot shows the joint angles inside their bounds, the force under each foot and the muscle activations.

plot_summary(summarize_states(standing, guess["states"]), title="Initial guess, seed 1")
plt.show()

# %%
# Render
# ------
# The pose that comes out of the random start, the likely-state optimisation, the floor placement and the muscle
# equilibrium, rendered with Blender. The contact law puts the body weight
# mostly on one foot here, because the guess only fixes the total of one body weight.
#
# .. image:: ../../_static/videos/initial_guess_3d.png
#    :alt: The pose of the initial guess rendered with muscles, contact spheres and foot force vectors
#    :width: 560px
#
# Blender is an optional dependency (``pip install biosym[render]``), so the page shows an image rendered beforehand
# (``docs/_scripts/make_example_videos.py initial_guess_3d``). To render the guess yourself, pass its states to
# ``biosym.results.render``:
#
# .. code-block:: python
#
#    from biosym.model.model import BiosymModel
#    from biosym.results import render
#
#    model = BiosymModel("docs/_models/sipp_runmad/sipp_runmad.yaml", compile_eom=False, fit_muscle_paths=False)
#    motion = render.prepare_motion(model, (guess["states"], None), cycles=1)
#    render.render_motion(motion, "guess.png", still_frame=0, contact_spheres=True, muscles=True, force_vectors=True)
