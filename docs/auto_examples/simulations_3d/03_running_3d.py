"""
Running in 3D
=============

This example predicts half a stride of running at 3.5 m/s with the 3D muscle model. The start is the standing solution
of the :ref:`standing example <sphx_glr_auto_examples_simulations_3d_02_standing_3d.py>`, as set in ``running3d.yaml``.
The second half of the stride is the mirror image of the first.

The solve takes 10 to 20 minutes on a desktop PC, so the documentation shows the stored result of an earlier run.
"""
# sphinx_gallery_thumbnail_path = '_static/videos/running_3d.png'
import os

import matplotlib.pyplot as plt
import numpy as np

from biosym.ocp.collocation import Collocation
from biosym.ocp.utils.speed import config_with_speed
from biosym.results.summary import load_summary, save_summary, summarize_solution
from biosym.utils.paths import find_repo_root

ROOT = find_repo_root()
RESULTS = os.path.join(ROOT, "examples", "_results")

# %%
# Solve
# -----
# ``config_with_speed`` sets the speed and the matching stride duration in a copy of the setup file. The solve looks
# like this:
#
# .. code-block:: python
#
#    running = Collocation(config_with_speed("examples/running3d.yaml", speed=3.5))
#    summary = summarize_solution(running, running.solve())
#    save_summary(summary, "examples/_results/running_3d_summary.pkl")

# sphinx_gallery_start_ignore
if os.environ.get("BIOSYM_EXAMPLE_FULL") == "1":
    os.chdir(ROOT)  # paths inside the YAML files are relative to the repository root
    running = Collocation(config_with_speed(os.path.join(ROOT, "examples", "running3d.yaml"), speed=3.5))
    save_summary(summarize_solution(running, running.solve()), os.path.join(RESULTS, "running_3d_summary.pkl"))
# sphinx_gallery_end_ignore

# %%
# Result
# ------
# The video shows the stored solution in slow motion. It plays two strides.
#
# .. raw:: html
#
#    <video class="bs-video" style="aspect-ratio: 16 / 9; max-width: 960px" poster="../../_static/videos/running_3d.png" autoplay loop muted playsinline controls>
#      <source src="../../_static/videos/running_3d.webm" type="video/webm">
#      <source src="../../_static/videos/running_3d.mp4" type="video/mp4">
#      <a href="../../_static/videos/running_3d.mp4">Download the video (mp4)</a>
#    </video>
#
# The plot compares the right leg of the simulation with measured running at 3.5 m/s. The measured curves are the
# treadmill runs of 28 runners from Fukuchi et al. (2017), *A public dataset of running biomechanics and the effects of
# running speed on lower extremity kinematics and kinetics*, PeerJ 5:e3298,
# `doi:10.7717/peerj.3298 <https://doi.org/10.7717/peerj.3298>`_ (CC BY 4.0). The grey band is the mean plus and minus
# one standard deviation between the runners. ``docs/_scripts/make_fukuchi_reference.py`` made the small data file.
#
# The simulation is a full stride: the second half is the first half with the left and right leg swapped. The start
# of a stride is not fixed in the simulation, so the whole stride is shifted in time by one common amount, the one
# that fits the vertical force best to the measured force. The shift is printed below the plot. The knee is shown as
# flexion, so up means more bent.

summary = load_summary(os.path.join(RESULTS, "running_3d_summary.pkl"))
if summary:
    names, q, n = summary["coordinates"], summary["q"], summary["q"].shape[0] - 1
    side = {s: [i for i, b in enumerate(summary["bodies"]) if b.endswith("_" + s)] for s in "rl"}
    force = {s: summary["vertical"][:, side[s]].sum(axis=1) for s in "rl"}
    ref = np.load(os.path.join(ROOT, "example_data", "fukuchi_running_3_5ms.npz"))

    def stride(first, second):
        """Full stride on 2n + 1 points: the first half, then the second half, then the start again."""
        full = np.concatenate([first[:-1], second[:-1]])
        return np.roll(full, shift)[np.r_[0:2 * n, 0]]

    # one circular shift for all curves, the one that minimises the mean absolute error of the vertical force
    full_force = np.concatenate([force["r"][:-1], force["l"][:-1]])
    errors = [np.mean(np.abs(np.roll(full_force, k) - ref["vgrf_mean"][:-1])) for k in range(2 * n)]
    shift = int(np.argmin(errors))
    sim = {}
    for key, joint in [("hip", "hip_flexion"), ("knee", "knee_angle"), ("ankle", "ankle_angle")]:
        r, l = (np.degrees(q[:, names.index(f"{joint}_{s}")]) for s in "rl")
        sim[key] = (-1 if key == "knee" else 1) * stride(r, l)
    sim["vgrf"] = stride(force["r"], force["l"])

    percent = np.linspace(0, 100, 2 * n + 1)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), layout="constrained")
    for ax, key, title, unit in zip(axes, ["hip", "knee", "ankle", "vgrf"],
                                    ["hip flexion", "knee flexion", "ankle dorsiflexion", "vertical force"],
                                    ["deg", "deg", "deg", "body weights"]):
        sign = -1 if key == "knee" else 1
        mean, sd = sign * ref[key + "_mean"], ref[key + "_sd"]
        ax.fill_between(ref["percent"], mean - sd, mean + sd, color="0.8", label="measured")
        ax.plot(ref["percent"], mean, color="0.4")
        ax.plot(percent, sim[key], color="tab:blue", lw=2, label="simulation")
        ax.set(title=title, ylabel=unit, xlabel="stride [%]", xlim=(0, 100))
    axes[0].legend()
    plt.show()
    moved = 100 * (shift - 2 * n * (shift > n)) / (2 * n)
    print(f"The stride starts {abs(moved):.0f} % of the stride {'later' if moved < 0 else 'earlier'} than the stored solution.")
