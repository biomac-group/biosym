"""
Compare several saved solutions side by side -- mesh refinement (40 vs 80
nodes), tolerance checks, multi-start runs, sensitivity runs.

    from biosym.results import compare_results
    compare_results(["Results/walk40", "Results/walk80"], labels=["40 nodes", "80 nodes"],
                    out="Results/mesh_check")

Each entry is a results stem (or its _summary.json). It needs the "summary"
output; with "timeseries" too, the coordinates are overlaid and their
differences quantified. Writes <out>_comparison.txt and, with plots,
<out>_comparison.pdf. Returns the comparison as a dict.

Differences are measured against the FIRST entry. Coordinate trajectories
are compared on a common 0-100 % axis of each solution's window, so solutions
with different node counts can be compared directly.
"""

from __future__ import annotations

import json
import os

import numpy as np


def _load(stem):
    stem = str(stem)
    for suf in ("_summary.json", ".json", "_solution.pkl", ".pkl"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    summ = None
    if os.path.isfile(stem + "_summary.json"):
        with open(stem + "_summary.json", encoding="utf-8") as f:
            summ = json.load(f)
    ts = None
    if os.path.isfile(stem + "_timeseries.csv"):
        M = np.genfromtxt(stem + "_timeseries.csv", delimiter=",", names=True)
        ts = {n: np.atleast_1d(M[n]) for n in M.dtype.names}
    if summ is None and ts is None:
        raise FileNotFoundError(f"no _summary.json or _timeseries.csv for {stem}")
    return stem, summ, ts


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def compare_results(entries, labels=None, out=None, plots=True):
    runs = [_load(e) for e in entries]
    labels = list(labels) if labels else [os.path.basename(s) for s, _, _ in runs]
    if out is None:
        out = os.path.join(os.path.dirname(runs[0][0]) or ".", "comparison")
    rows = {}

    def put(key, vals):
        if any(v is not None for v in vals):
            rows[key] = vals

    M = [r[1] or {} for r in runs]
    put("status", [_get(m, "metrics", "solver", "status") for m in M])
    put("objective", [_get(m, "metrics", "objectives", "total") for m in M])
    terms = []
    for m in M:
        terms += [t for t in (_get(m, "metrics", "objectives", "terms") or {}) if t not in terms]
    for t in terms:
        put(f"  {t}", [_get(m, "metrics", "objectives", "terms", t, "weighted") for m in M])
    put("max constraint violation", [_get(m, "metrics", "constraints", "max_violation") for m in M])
    put("nodes", [_get(m, "metrics", "timing", "nodes") for m in M])
    put("wall time (s)", [_get(m, "metrics", "solver", "wall_time_total") for m in M])
    put("mean limb duty factor", [_get(m, "metrics", "gait", "mean_limb_duty_factor") for m in M])
    put("limb phase", [_get(m, "metrics", "gait", "limb_phase") for m in M])
    put("CoT+ (mechanical)", [_get(m, "metrics", "energetics", "cost_of_transport_positive")
                              for m in M])
    put("support min (% BW)", [_get(m, "metrics", "contacts", "support_min_pct_bw") for m in M])
    limbs = []
    for m in M:
        limbs += [k for k in (_get(m, "metrics", "gait", "limbs") or {}) if k not in limbs]
    for k in limbs:
        put(f"duty {k}", [_get(m, "metrics", "gait", "limbs", k, "duty") for m in M])
        put(f"touchdown % {k}", [_get(m, "metrics", "gait", "limbs", k, "touchdown_pct") for m in M])
    coords = []
    for m in M:
        coords += [c for c in (_get(m, "metrics", "kinematics", "coordinates") or {})
                   if c not in coords]
    rom = {c: [_get(m, "metrics", "kinematics", "coordinates", c, "range") for m in M]
           for c in coords}

    # Trajectory differences on a common % axis.
    traj = {}
    T = [r[2] for r in runs]
    if all(t is not None for t in T):
        qcols = [c for c in T[0] if c.startswith("q_") and all(c in t for t in T)]
        x = np.linspace(0, 100, 101)
        for c in qcols:
            curves = []
            for t in T:
                y = np.asarray(t[c], float)
                curves.append(np.interp(x, np.linspace(0, 100, y.size), y))
            rot = not c.endswith(("_tx", "_ty", "_tz"))
            sc = 180 / np.pi if rot else 1000.0
            traj[c] = dict(unit="deg" if rot else "mm", x=x, curves=[sc * y for y in curves],
                           rms_vs_first=[float(np.sqrt(np.mean((sc * (y - curves[0])) ** 2)))
                                         for y in curves])

    lines = ["=" * 78, "COMPARISON OF SOLUTIONS", "=" * 78]
    for lab, (stem, _, _) in zip(labels, runs):
        lines.append(f"  {lab:<20} {stem}")
    w = max(12, max(len(lab) for lab in labels) + 2)
    hdr = f"  {'':<30}" + "".join(f"{lab:>{w}}" for lab in labels)
    lines += ["", "-" * 78, "KEY NUMBERS", "-" * 78, hdr]
    for k, vals in rows.items():
        lines.append(f"  {k:<30}" + "".join(f"{_fmt(v):>{w}}" for v in vals))
    if rom:
        lines += ["", "-" * 78, "RANGE OF MOTION (full stride; deg or m)", "-" * 78, hdr]
        for c, vals in rom.items():
            lines.append(f"  {c:<30}" + "".join(f"{_fmt(v):>{w}}" for v in vals))
    if traj:
        lines += ["", "-" * 78, "RMS DIFFERENCE OF THE TRAJECTORY FROM THE FIRST SOLUTION", "-" * 78,
                  hdr]
        for c, e in traj.items():
            lines.append(f"  {c + ' (' + e['unit'] + ')':<30}"
                         + "".join(f"{_fmt(v):>{w}}" for v in e["rms_vs_first"]))
        ang = np.array([e["rms_vs_first"] for e in traj.values() if e["unit"] == "deg"])
        if ang.size:
            lines.append(f"  {'mean over angles (deg)':<30}" + "".join(f"{_fmt(v):>{w}}"
                                                                       for v in ang.mean(axis=0)))
    else:
        lines += ["", "  (write the 'timeseries' output to compare trajectories)"]
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    txt = f"{out}_comparison.txt"
    with open(txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    files = [txt]
    if plots and traj:
        files.append(_plot(traj, labels, f"{out}_comparison.pdf"))
    return dict(rows=rows, range_of_motion=rom,
                trajectory_rms={c: e["rms_vs_first"] for c, e in traj.items()}, files=files)


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _plot(traj, labels, path):
    from .plots import STYLE, _grid, _plt, agg_backend
    with agg_backend():
        plt = _plt()
        with plt.rc_context(STYLE):
            keys = [c for c, e in traj.items() if np.ptp(np.concatenate(e["curves"])) > 1e-9]
            fig, axes, grid = _grid(len(keys), ncols=4)
            for ax, c in zip(axes, keys):
                e = traj[c]
                for k, (y, lab) in enumerate(zip(e["curves"], labels)):
                    ax.plot(e["x"], y, lw=1.8 if k == 0 else 1.2, ls="-" if k == 0 else "--",
                            label=lab)
                ax.set_title(c[2:] if c.startswith("q_") else c)
                ax.set_ylabel(e["unit"])
                ax.margins(x=0)
            for ax in axes[-min(len(axes), grid.shape[1]):]:
                ax.set_xlabel("% of window")
            h, lab = axes[0].get_legend_handles_labels()
            fig.legend(h, lab, loc="upper right", ncol=min(len(lab), 6))
            fig.suptitle("Coordinates of the compared solutions", x=0.01, ha="left")
            fig.tight_layout(rect=(0, 0, 1, 0.93))
            fig.savefig(path)
            plt.close(fig)
    return path
