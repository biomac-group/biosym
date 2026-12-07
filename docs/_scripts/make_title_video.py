"""
Render the title video and poster of the documentation landing page.

Writes ``<out>/title.mp4`` (H.264), ``<out>/title.webm`` (VP9, for browsers and previews without H.264) and
``<out>/title.png`` (poster), all from the same frames: 1920x1080, 30 fps, three cycles, on the dark docs background,
with the contact spheres and the muscles as in the interactive viewer. Needs ``pip install biosym[render]`` and ffmpeg.

Example::

    uv run python docs/_scripts/make_title_video.py docs/_models/sipp_runmad/sipp_runmad.yaml \\
        /path/to/inst35/v3.50/seed2.pkl docs/_static --slowdown 2

Check that the solution has converged before using it (a half-solved result makes a bad title).
"""

import argparse
from pathlib import Path

from biosym.model.model import BiosymModel
from biosym.results import render


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", help="model yaml (with its Geometry folder)")
    ap.add_argument("solution", help="solution pickle")
    ap.add_argument("out", help="output folder, normally docs/_static")
    ap.add_argument("--name", default="title", help="file stem, e.g. title_provisional (default title)")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--slowdown", type=float, default=1.0, help="2 plays at half speed")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--camera", default="three_quarter", choices=sorted(render.CAMERAS))
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--no-muscles", action="store_true", help="faster render without the muscles")
    ap.add_argument("--no-spheres", action="store_true", help="without the contact spheres")
    ap.add_argument("--poster-frame", type=float, default=0.15, help="poster position in the clip, 0 to 1")
    args = ap.parse_args(argv)

    w, h = (int(s) for s in args.size.lower().split("x"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = BiosymModel(args.model, compile_eom=False, fit_muscle_paths=False)
    motion = render.prepare_motion(model, args.solution, args.cycles, fps=args.fps, slowdown=args.slowdown)
    print(render.render_motion(motion, out / f"{args.name}.mp4", size=(w, h), camera=args.camera, samples=args.samples,
                               contact_spheres=not args.no_spheres, muscles=not args.no_muscles,
                               formats=("mp4", "webm"), poster=args.poster_frame))


if __name__ == "__main__":
    main()
