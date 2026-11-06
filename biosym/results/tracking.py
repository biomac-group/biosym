"""
Comparison with experimental data (inverse-kinematics angles and ground
reaction forces) -- the capability of the former biosym reporting.py,
generalised. For example::

    save_results(ocp, sol, path, tracking=True)            # files from the setup
    save_results(ocp, sol, path, tracking=dict(
        ik_file="subject01_ik.mot", grf_file="subject01_grf.mot",
        coordinates={"knee_r": ("knee_angle_r_mean", -1)},  # optional overrides
    ))

Sources, as in the old reporting.py:

* `IK_file` under collocation.settings, `grf_file` (and `trc_file`) in the
  first objective args that name them -- or given explicitly here;
* several trials solved together: `trials=[dict(ik_file=, grf_file=,
  n_frames=), ...]` (the solution holds the trials' nodes back to back).

Relative paths resolve against the setup file's folder first, then the
repository's example_data/ folder.

Experimental cycles come from biosym.utils.segment_gait_cycles.
segment_gait_averages (heel-strike segmentation, averaged, resampled to the
trial's node count). Coordinates are matched by name: "<coordinate>_mean",
then the alias table below (gait2d names), then `coordinates=` overrides
{coordinate: (column, sign)}. Angles are compared in degrees; the
experimental unit is detected (values beyond 2 pi are degrees) unless
`ik_units` is "deg" or "rad". GRFs are compared per side (sum of that side's
contacts) in % body weight.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from .data import safe, side_key

#: {coordinate (without q_): (IK column, sign)} -- the old reporting.py table.
DEFAULT_IK_ALIASES = {
    "hip_r": ("hip_flexion_r_mean", 1), "hip_l": ("hip_flexion_l_mean", 1),
    "knee_r": ("knee_angle_r_mean", -1), "knee_l": ("knee_angle_l_mean", -1),
    "ankle_r": ("ankle_angle_r_mean", 1), "ankle_l": ("ankle_angle_l_mean", 1),
    "pelvis_tx": ("pelvis_tx_mean", 1), "pelvis_ty": ("pelvis_ty_mean", 1),
    "pelvis_tilt": ("pelvis_tilt_mean", 1),
}
#: Experimental GRF columns per side and axis (the old reporting.py's).
DEFAULT_GRF_COLUMNS = {
    "r": {"x": "ground_force_vx_mean", "y": "ground_force_vy_mean", "z": "ground_force_vz_mean"},
    "l": {"x": "1_ground_force_vx_mean", "y": "1_ground_force_vy_mean",
          "z": "1_ground_force_vz_mean"},
}


# ======================================================================
# files
# ======================================================================
def get_trial_files_from_settings(settings):
    """(ik_file, grf_file, trc_file) from setup settings, as reporting.py did."""
    settings = settings or {}
    ik = (settings.get("settings") or {}).get("IK_file") if isinstance(
        settings.get("settings"), dict) else None
    grf = trc = None
    for obj in settings.get("objectives") or []:
        args = (obj or {}).get("args") or {}
        if isinstance(args, dict):
            grf = grf or args.get("grf_file")
            trc = trc or args.get("trc_file")
            ik = ik or args.get("ik_file")
    return ik, grf, trc


def resolve_path(path_value, yaml_path=None):
    """Absolute path; YAML-relative if that exists; else repo example_data/."""
    p = os.path.expanduser(str(path_value))
    if os.path.isabs(p):
        return p
    if yaml_path:
        cand = (Path(os.path.expanduser(yaml_path)).resolve().parent / p).resolve()
        if cand.exists():
            return str(cand)
    if os.path.exists(p):
        return os.path.abspath(p)
    data_dir = (Path(__file__).resolve().parents[2] / "example_data").resolve()
    return str((data_dir / p).resolve())


# ======================================================================
# build
# ======================================================================
def build_tracking(data, settings, spec=True):
    """Experimental reference matched to the solution, or None (with a warning).

    Returns dict(x, coords={name: dict(sim, exp)}, grf={label: dict(sim, exp)},
    separators=[x...], sources=[...]); x is % of the (concatenated) cycles.
    """
    spec = {} if spec in (True, None) else dict(spec)
    yaml_path = spec.get("yaml_path") or (settings or {}).get("yaml_path")
    trials = spec.get("trials")
    # A half-stride solution is compared over the full stride it implies.
    Qsim, sim_grf = data.q, _sim_grf_by_side(data)
    if getattr(data, "half_cycle", False) and not data.is_static and data.h and not trials:
        from .data import mirror_index
        from .writers import _repeat_window, full_cycle
        Qsim = full_cycle(data)[1]
        if data.contact_force is not None:
            F = _repeat_window(data, data.contact_force, mirror_index(list(data.contact_names)),
                               shift_axis=False)[1]
            sim_grf = _sim_grf_by_side(data, F)
    n_sim = Qsim.shape[0]
    if not trials:
        ik, grf, _ = get_trial_files_from_settings(settings)
        ik, grf = spec.get("ik_file", ik), spec.get("grf_file", grf)
        if not ik and not grf:
            data.warnings.append("tracking: no IK_file / grf_file in the setup and none given")
            return None
        trials = [dict(ik_file=ik, grf_file=grf, n_frames=n_sim)]
    try:
        from biosym.utils.segment_gait_cycles import segment_gait_averages
    except Exception as exc:
        data.warnings.append(f"tracking: biosym.utils.segment_gait_cycles unavailable ({exc})")
        return None

    aliases = dict(DEFAULT_IK_ALIASES)
    aliases.update(spec.get("coordinates") or {})
    grf_cols = spec.get("grf_columns") or DEFAULT_GRF_COLUMNS
    units = str(spec.get("ik_units", "auto")).lower()

    xs, coords, grf, seps, sources = [], {}, {}, [], []
    start, x0 = 0, 0.0
    for t in trials:
        n = int(t.get("n_frames") or n_sim)
        end = min(start + n, n_sim)
        if end <= start:
            break
        x = np.linspace(x0, x0 + 100.0, end - start)
        ik_df = grf_df = None
        if t.get("ik_file"):
            p = resolve_path(t["ik_file"], yaml_path)
            ik_df = safe(lambda p=p, t=t: segment_gait_averages(
                grf_file=resolve_path(t["grf_file"], yaml_path) if t.get("grf_file") else None,
                ik_file=p, trc_file=None, n_points=end - start)[0])
            sources.append(p)
            if ik_df is None:
                data.warnings.append(f"tracking: could not segment {p}")
        if t.get("grf_file"):
            p = resolve_path(t["grf_file"], yaml_path)
            grf_df = safe(lambda p=p: segment_gait_averages(
                grf_file=p, ik_file=None, trc_file=None, n_points=end - start)[1])
            sources.append(p)
            if grf_df is None:
                data.warnings.append(f"tracking: could not segment {p}")
        if ik_df is not None:
            for i, name in enumerate(data.coord_names):
                base = name[2:] if name.startswith("q_") else name
                col, sign = None, 1
                if f"{base}_mean" in ik_df.columns:
                    col = f"{base}_mean"
                short = re.sub(r"_r[xyz]$", "", base)      # hip_r_rz -> hip_r
                for key in (short, base):
                    if key in aliases and aliases[key][0] in ik_df.columns:
                        col, sign = aliases[key]
                if col is None:
                    continue
                exp = sign * np.asarray(ik_df[col], dtype=float)
                sim = Qsim[start:end, i]
                if data.coord_kind[i] == "rot":
                    sim = np.degrees(sim)
                    deg = units == "deg" or (units == "auto" and np.nanmax(np.abs(exp)) > 2 * np.pi)
                    if not deg:
                        exp = np.degrees(exp)
                e = coords.setdefault(base, dict(sim=[], exp=[], x=[], column=col,
                                                 unit="deg" if data.coord_kind[i] == "rot" else "m"))
                e["sim"].append(sim)
                e["exp"].append(_fit(exp, end - start))
                e["x"].append(x)
        if grf_df is not None and sim_grf:
            for side, axes in grf_cols.items():
                for ax, col in axes.items():
                    a = "xyz".index(ax)
                    if col not in grf_df.columns or (side, a) not in sim_grf:
                        continue
                    exp = 100 * np.asarray(grf_df[col], dtype=float) / data.weight
                    sim = sim_grf[(side, a)][start:end]
                    e = grf.setdefault(f"{side.upper()} F{ax}", dict(sim=[], exp=[], x=[],
                                                                      column=col, unit="% BW"))
                    e["sim"].append(sim)
                    e["exp"].append(_fit(exp, end - start))
                    e["x"].append(x)
        xs.append(x)
        start, x0 = end, x0 + 100.0
        seps.append(x0)
    if not coords and not grf:
        data.warnings.append("tracking: no simulated quantity matched the experimental columns")
        return None
    cat = lambda e: {k: (np.concatenate(v) if isinstance(v, list) else v)   # noqa: E731
                     for k, v in e.items()}
    return dict(coords={k: cat(v) for k, v in coords.items()},
                grf={k: cat(v) for k, v in grf.items()},
                separators=seps[:-1], sources=sources, n_trials=len(xs))


def _fit(y, n):
    y = np.asarray(y, dtype=float).ravel()
    if y.size == n:
        return y
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, y.size), y)


def _sim_grf_by_side(data, F=None):
    """{(side, axis): (n,) % BW} -- contact forces summed per side, or the
    model's ext_forces states ([Lx, Ly, Lz, Rx, Ry, Rz]) when there is no
    contact model in the data."""
    out = {}
    F = data.contact_force if F is None else F
    if F is not None:
        for side in ("r", "l"):
            idx = [c for c, n in enumerate(data.contact_names)
                   if (side_key(n) or (None, None))[1] == side
                   or (side_key(data.contact_bodies[c]) or (None, None))[1] == side]
            if idx:
                for a in range(3):
                    out[(side, a)] = 100 * F[:, idx, a].sum(axis=1) / data.weight
        return out
    ef = getattr(data, "ext_forces", None)
    if ef is not None and ef.shape[1] >= 6:
        for a in range(3):
            out[("l", a)] = 100 * ef[:, a] / data.weight
            out[("r", a)] = 100 * ef[:, 3 + a] / data.weight
    return out


# ======================================================================
# errors
# ======================================================================
def tracking_errors(tr):
    """RMSE, mean absolute error, max error, R^2 and correlation per series."""
    def stats(e):
        s, x = np.asarray(e["sim"], float), np.asarray(e["exp"], float)
        ok = np.isfinite(s) & np.isfinite(x)
        if ok.sum() < 2:
            return None
        s, x = s[ok], x[ok]
        d = s - x
        ss = float(np.sum((x - x.mean()) ** 2))
        r = float(np.corrcoef(s, x)[0, 1]) if np.std(s) > 0 and np.std(x) > 0 else None
        return dict(unit=e.get("unit"), column=e.get("column"),
                    rmse=float(np.sqrt(np.mean(d ** 2))), mae=float(np.mean(np.abs(d))),
                    max_error=float(np.max(np.abs(d))),
                    r2=(1 - float(np.sum(d ** 2)) / ss) if ss > 0 else None, corr=r)
    out = dict(coordinates={k: v for k, v in ((k, stats(e)) for k, e in tr["coords"].items()) if v},
               grf={k: v for k, v in ((k, stats(e)) for k, e in tr["grf"].items()) if v},
               sources=tr.get("sources", []), n_trials=tr.get("n_trials", 1))
    ang = [v["rmse"] for v in out["coordinates"].values() if v["unit"] == "deg"]
    if ang:
        out["mean_angle_rmse_deg"] = float(np.mean(ang))
    if out["grf"]:
        out["mean_grf_rmse_pct_bw"] = float(np.mean([v["rmse"] for v in out["grf"].values()]))
    return out
