"""
Make the videos of the gallery examples.

Writes three files per video into ``docs/_static/videos``: ``<name>.mp4`` (H.264), ``<name>.webm`` (VP9) and
``<name>.png`` (poster, also the gallery thumbnail). The pages of the examples play them with a ``<video>`` tag.

* ``walking_2d`` (basic example 02) and ``running_sliding_2d`` (advanced example 01) are stick figure animations. They use the
  solutions that the examples save to ``~/.biosym``. Run the examples once before, or the script stops with a hint.
* ``running_3d`` (3D example 03) is rendered with Blender from ``examples/_results/running_3d_solution.pkl``. It needs
  ``pip install biosym[render]``. Without Blender it is skipped.

* ``standing_3d`` (3D example 02) is a still image (``standing_3d.png``, also the thumbnail), rendered with Blender from
  ``examples/_results/standing_3d_solution.pkl`` with the muscles, the contact spheres and the foot force vectors.

* ``initial_guess_3d`` (3D example 01) is a still image of the pose that ``make_prior_guess`` returns (seed 1), rendered
  like ``standing_3d``.

The other examples make no motion, so they have no video. Every file is 720p or smaller and under 2 MB.
ffmpeg must be on the PATH.

Run it from the repository root::

    uv run python docs/_scripts/make_example_videos.py            # all videos
    uv run python docs/_scripts/make_example_videos.py walking_2d  # only one
"""

import argparse
import ast
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "_static" / "videos"
FPS = 25


def _register_sliding_contact_model():
    """
    Register the ``huntcrossley_sliding`` contact model that advanced example 01 defines for itself.

    The example is a script that solves on import, so only its imports and the class definition are executed.
    """
    source = (ROOT / "examples" / "advanced" / "01_sliding_contact_gait2d.py").read_text()
    nodes = [n for n in ast.parse(source).body
             if isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.ClassDef) and n.name == "SlidingHuntCrossley")]
    namespace = {"__name__": "sliding_example_class"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "01_sliding_contact_gait2d.py", "exec"), namespace)
    from biosym.model.contact import contact_parser
    contact_parser.register_contact_model("huntcrossley_sliding", namespace["SlidingHuntCrossley"])


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


def _finish(mp4, poster_at=0.3):
    """Write the webm and the poster next to ``mp4`` (the mp4 must already be H.264 yuv420p)."""
    webm = mp4.with_suffix(".webm")
    _ffmpeg("-i", mp4, "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-b:v", "0", "-crf", "34", "-row-mt", "1", "-an", webm)
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)],
                         capture_output=True, text=True, check=True)
    _ffmpeg("-ss", float(out.stdout) * poster_at, "-i", mp4, "-frames:v", 1, mp4.with_suffix(".png"))


def _mirrored_stride(model, states, globals_):
    """
    Build a full stride from a symmetric half-cycle solution.

    The second half is the first half with right and left swapped. The forward position continues from the end
    of the first half, so the figure keeps advancing, and the last pose equals the first pose (seamless loop).

    Parameters
    ----------
    model : BiosymModel
        Model of the solution (gives the right/left pairs of the coordinates).
    states : biosym.utils.states.States
        Half-cycle solution; its last node is the mirror of its first node.
    globals_ : biosym.utils.states.Globals
        Globals of the solution; ``dur`` is doubled.

    Returns
    -------
        ``(States, Globals)`` of the full stride.
    """
    import jax.numpy as jnp

    from biosym.constraints.periodicity import get_symmetry_indices
    from biosym.utils.states import States

    parts = [jnp.asarray(x) for x in (states.q, states.qd, states.gc_model, states.actuator_model)]
    sizes = [p.shape[1] for p in parts]
    # node vector (q, qd, contact states, actuator states): swap the right/left pairs; nothing flips in the sagittal plane
    perm = get_symmetry_indices(model)
    node = jnp.concatenate(parts, axis=1)
    mirrored = node[:, perm]
    mirrored = mirrored.at[:, 0].add(node[-1, 0] - mirrored[0, 0])  # pelvis_tx keeps advancing
    both = jnp.concatenate([node[:-1], mirrored[:-1]])
    edges = [0, sizes[0], sizes[0] + sizes[1], sum(sizes[:3]), sum(sizes)]
    q, qd, gc, act = (both[:, edges[i] : edges[i + 1]] for i in range(4))
    full = States(q=q, qd=qd, gc_model=gc, actuator_model=act)
    return full, globals_.replace(dur=2 * globals_.dur)


def _stick_video(name, yaml_file, pickle_file, slow=1.0, mirror=False):
    """Stick figure video of a saved 2D solution (``mirror=True``: half cycle, shown as a full stride)."""
    import pickle

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    from biosym.ocp.collocation import Collocation
    from biosym.results import stickfigure

    pickle_file = Path(pickle_file).expanduser()
    if not pickle_file.exists():
        raise SystemExit(f"{pickle_file} is missing. Run the matching example first.")
    os.chdir(ROOT)
    model = Collocation(str(ROOT / yaml_file)).model
    states, globals_ = pickle.load(open(pickle_file, "rb"))[0]
    if mirror:
        states, globals_ = _mirrored_stride(model, states, globals_)
    dt = float(globals_.dur) / len(states.q) if hasattr(globals_, "dur") else 0.01
    # play at FPS frames per second: playback_speed is real time divided by video time
    playback_speed = dt * FPS / slow
    anim = stickfigure.plot_stick_figure(model, (states, globals_), notebook=False, show=False, playback_speed=playback_speed,
                                       plot_expected=not mirror)  # the measured markers cover only the half cycle
    fig = plt.gcf()
    fig.set_size_inches(7.2, 4.4)
    out = OUT / f"{name}.mp4"
    writer = FFMpegWriter(fps=FPS, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart",
                                      "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white"])
    anim.save(out, writer=writer, dpi=100)
    plt.close(fig)
    _finish(out)
    return out


def _render_video(name, yaml_file, pickle_file, cycles=2, slowdown=2.5, size=(960, 540)):
    """Blender video of a saved 3D solution."""
    from biosym.model.model import BiosymModel
    from biosym.results import render

    os.chdir(ROOT)
    model = BiosymModel(str(ROOT / yaml_file), compile_eom=False, fit_muscle_paths=False)
    motion = render.prepare_motion(model, str(ROOT / pickle_file), cycles, fps=30, slowdown=slowdown)
    out = OUT / f"{name}.mp4"
    render.render_motion(motion, out, size=size, samples=16, contact_spheres=True, muscles=True,
                         formats=("mp4", "webm"), poster=0.15)
    return out


def _render_guess_still(name, yaml_file, size=(1000, 1000), seed=1, **kwargs):
    """Blender still image (``<name>.png``) of the pose of ``make_prior_guess``, built as in 3D example 01."""
    from biosym.model.model import BiosymModel
    from biosym.ocp.collocation import Collocation
    from biosym.ocp.utils.prior_guess import make_prior_guess
    from biosym.results import render

    os.chdir(ROOT)
    standing = Collocation(str(ROOT / "examples" / "standing3d.yaml"))
    guess = make_prior_guess(standing.model, standing.settings, standing.initial_guess_states, seed=seed)
    model = BiosymModel(str(ROOT / yaml_file), compile_eom=False, fit_muscle_paths=False)
    motion = render.prepare_motion(model, (guess["states"], guess.get("globals")), cycles=1)
    out = OUT / f"{name}.png"
    render.render_motion(motion, out, size=size, samples=64, contact_spheres=True, muscles=True, still_frame=0, **kwargs)
    return out


def _render_still(name, yaml_file, pickle_file, size=(1000, 1000), **kwargs):
    """Blender still image (``<name>.png``) of a saved 3D solution with muscles, contact spheres and force vectors."""
    from biosym.model.model import BiosymModel
    from biosym.results import render

    os.chdir(ROOT)
    model = BiosymModel(str(ROOT / yaml_file), compile_eom=False, fit_muscle_paths=False)
    motion = render.prepare_motion(model, str(ROOT / pickle_file), cycles=1)
    out = OUT / f"{name}.png"
    render.render_motion(motion, out, size=size, samples=64, contact_spheres=True, muscles=True, still_frame=0, **kwargs)
    return out


VIDEOS = {
    "walking_2d": lambda: _stick_video("walking_2d", "examples/walking2d.yaml", "~/.biosym/walking2d_tracking.pkl", slow=1.0, mirror=True),
    "running_sliding_2d": lambda: (_register_sliding_contact_model(), _stick_video(
        "running_sliding_2d", "examples/models/sliding_contact/running2d_sliding.yaml", "~/.biosym/running2d_sliding.pkl"))[1],
    "running_3d": lambda: _render_video(
        "running_3d", "docs/_models/sipp_runmad/sipp_runmad.yaml", "examples/_results/running_3d_solution.pkl"),
    "standing_3d": lambda: _render_still(
        "standing_3d", "docs/_models/sipp_runmad/sipp_runmad.yaml", "examples/_results/standing_3d_solution.pkl",
        camera=(1.9, -2.5, 0.5), focal_length=50, muscle_alpha=0.5, force_scale=1.0),
    "initial_guess_3d": lambda: _render_guess_still(
        "initial_guess_3d", "docs/_models/sipp_runmad/sipp_runmad.yaml",
        camera=(1.9, -2.5, 0.5), focal_length=50, muscle_alpha=0.5, force_scale=1.0),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", choices=list(VIDEOS), help="videos to make (default all)")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.names or VIDEOS:
        print("making", name, flush=True)
        print(VIDEOS[name](), flush=True)


if __name__ == "__main__":
    main()
