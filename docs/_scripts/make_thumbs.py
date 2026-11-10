"""
Render one 16:9 still per example result into ``docs/_static/thumbs/<example>.png``.

Each entry is ``NAME=MODEL.yaml::SOLUTION.pkl``; a model shared by several entries is loaded once. Needs
``pip install biosym[render]``. Models without mesh geometry (the 2D examples) cannot be rendered.

Example::

    uv run python docs/_scripts/make_thumbs.py \\
        "walking_3d=docs/_models/sipp_runmad/sipp_runmad.yaml::results/walking.pkl"
"""

import argparse
from pathlib import Path

from biosym.model.model import BiosymModel
from biosym.results import render


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("entries", nargs="+", help="NAME=MODEL.yaml::SOLUTION.pkl")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "_static" / "thumbs"))
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--position", type=float, default=0.1, help="frame in the motion, 0 to 1")
    ap.add_argument("--camera", default="three_quarter", choices=sorted(render.CAMERAS))
    args = ap.parse_args(argv)

    w, h = (int(s) for s in args.size.lower().split("x"))
    jobs = {}
    for entry in args.entries:
        name, spec = entry.split("=", 1)
        model, solution = spec.split("::", 1)
        jobs.setdefault(model, []).append((name, solution))
    for model_file, items in jobs.items():
        model = BiosymModel(model_file, compile_eom=False, fit_muscle_paths=False)
        for name, solution in items:
            motion = render.prepare_motion(model, solution, args.cycles)
            frame = int(args.position * (len(motion["R"]) - 1))
            print(render.render_motion(motion, Path(args.out) / f"{name}.png", size=(w, h), camera=args.camera,
                                       still_frame=frame))


if __name__ == "__main__":
    main()
