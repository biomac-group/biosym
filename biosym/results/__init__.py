"""
biosym.results -- save, report and export solutions of biosym problems.

One call after a solve:

    from biosym.results import save_results
    solution = ocp.solve()
    res = save_results(ocp, solution, "Results/walk/walking",
                       outputs=["report", "summary", "mot", "plots"],
                       osim="Models/gait2d.osim")

or from the setup file, so Collocation.solve() does it itself:

    settings:
      output:
        file: Results/walk/walking.pkl
        results:                       # or just `results: true` for the defaults
          outputs: [report, summary, mot, grf, plots]
          plots: [kinematics, kinetics, contacts]
          osim: Models/gait2d.osim
          cycle: auto                  # half | full | auto (see below)
          mot_strides: 10              # .mot / _grf.mot hold 10 strides

Stride window (cycle)
---------------------
A periodic gait can be solved over a FULL stride (periodicity without
symmetry; the usual practice) or over HALF a stride (periodicity with
left/right symmetry: the second half is the mirror image of the first).
`cycle` says which: "half", "full", or "auto" (default) -- detected from the
periodicity constraint's `symmetry` argument. Every stride statistic, plot
and file then uses the full stride: a half window is completed by its
mirror, a full window is used as it is.

OpenSim files over several strides
----------------------------------
`mot_strides: N` writes N consecutive strides into <stem>.mot and the
_grf.mot (the solved stride repeated, shifted forward by the distance
travelled per stride), so OpenSim plays a continuous walk; `mot_duration:
seconds` does the same with N = enough strides to last that long. Only the
OpenSim files change; metrics and plots always describe one stride.
Default: one full stride for periodic problems, the window as solved
otherwise.
Outputs (choose any; files are named <stem>_<suffix>)
-----------------------------------------------------

.. code-block:: text

  report      <stem>_report.txt     everything, human-readable: solver status,
                                    problem definition, every objective and
                                    constraint, all metrics, warnings, files
  summary     <stem>_summary.json   the same numbers, machine-readable
  mot         <stem>.mot            coordinates for OpenSim (File > Load Motion)
  grf         <stem>_grf.mot + .xml contact forces as OpenSim ExternalLoads
  timeseries  <stem>_timeseries.csv every per-node quantity, one wide table
  plots       <stem>_plots.pdf      selected figures, one multi-page PDF
                                    (add "convergence" to plots for the
                                    iteration log as a figure)
  animation   <stem>.html           stick figure (or .gif/.mp4 via animation_format)
  solution    <stem>_solution.pkl   solution + settings + summary, for
                                    load_results() and re-reporting
  iterations  <stem>_iterations.csv objective terms, constraint violations and
                                    IPOPT inf_pr/inf_du/mu per logged iteration
                                    (needs settings.enable_logging: true)

Default: report, summary, mot, solution -- four files.

Plots (plots=[...], see plots.PLOT_GROUPS)
------------------------------------------

summary, kinematics, velocities, accelerations, kinetics, controls, power,
muscles, contacts, gait, stick, tracking, convergence. Default: summary, kinematics,
kinetics, contacts, gait. Trajectories are drawn over the full stride
(a half-stride window plus its mirror); static solutions get bar and
range charts.

Also in this package
--------------------

.. code-block:: text

  stickfigure   plot_stick_figure (formerly biosym.visualization.stickfigure)
  tracking      comparison with experimental IK / GRF (tracking=...)
  compare       compare_results(): several saved solutions side by side
                (mesh refinement, multi-start, sensitivity runs)

From the former reporting.py (everything it gave, and where it is now)
-----------------------------------------------------------------------

.. code-block:: text

  objectives with weights and weighted values   report: OBJECTIVES
  constraints with weights and residuals        report: CONSTRAINTS (weight, max
                                                violation, max |g|, margins)
  convergence status, iterations, IPOPT         report: SOLVER (final inf_pr,
    statistics (objective, inf_pr, inf_du,        inf_du, mu, overall NLP error)
    overall NLP error)
  IPOPT iteration log (.txt)                    iterations output (.csv) and the
                                                "convergence" plot
  tunable constants, initial vs final           constants=dict(names, initial, final)
                                                -> report: TUNABLE CONSTANTS
  report_variables.csv (all states and derived  timeseries output: every state field
    series, muscle/tendon forces, activations,    (incl. tau / joint moments, ext
    actuator torques)                             forces, contact-model states),
                                                  controls, forces, muscle forces
  angle and GRF plots vs IK / GRF files, also   tracking=True (files from the setup)
    multi-trial (trials_config)                   or tracking=dict(trials=[...]) ->
                                                  "tracking" plot + RMSE/R2 table
  joint accelerations, joint moments,           "accelerations", "kinetics",
    activations, actuator torques (one PNG        "controls" (+ heat map), "muscles"
    each)                                         plots; plot_format="png" for files

Metrics
-------
`metrics="all"` (default) or a list of groups: solver, objectives,
constraints, binding, timing, kinematics, symmetry, kinetics, energetics,
contacts, gait, bodies, muscles, tracking, constants -- plus anything
registered with @register_metric or passed as
custom_metrics={name: fn(data, opts) -> dict}. Statistics of half-stride
solutions are taken over the full stride.
"""

from __future__ import annotations

import os

from .compare import compare_results
from .data import ResultData, collect
from .metrics import DEFAULT_GROUPS, compute, register_metric, resolve_groups
from .plots import DEFAULT_PLOTS, PLOT_GROUPS, save_animation, save_plots
from .writers import (brief_text, load_results, read_mot, report_text, summarize_settings,
                      timeseries, write_coordinates_mot, write_csv, write_grf, write_json,
                      write_mot, write_pickle)

__all__ = ["save_results", "load_results", "report_from_file", "collect", "ResultData",
           "register_metric", "write_mot", "read_mot", "compare_results", "OUTPUTS",
           "DEFAULT_OUTPUTS", "PLOT_GROUPS", "DEFAULT_PLOTS", "DEFAULT_GROUPS"]

OUTPUTS = ("report", "summary", "mot", "grf", "timeseries", "plots", "animation", "solution",
           "iterations")
DEFAULT_OUTPUTS = ("report", "summary", "mot", "solution")


def save_results(ocp, solution, path=None, outputs=DEFAULT_OUTPUTS, metrics="all",
                 plots=DEFAULT_PLOTS, plot_format="pdf", osim=None, title=None,
                 full_cycle=None, n_cycles=None, mirror_negate=(), track_bodies=None,
                 leg_length=None, load_frac=0.05, half_cycle=None, custom_metrics=None,
                 animation_format="html", animation_kwargs=None, verbose="brief",
                 limbs=None, tracking=None, constants=None, cycle="auto",
                 mot_strides=None, mot_duration=None):
    """Compute metrics for a solved problem and write the requested files.

    Parameters
    ----------
    ocp : Collocation
    solution : the namedtuple from ocp.solve(), or (states, globals)
    path : str
        Output stem, e.g. "Results/walk/walking" (an extension is dropped).
        Default: the stem of settings.output.file, else "./results".
    outputs : list of str or "all"
        Any of OUTPUTS. See the module docstring.
    metrics : "all" or list of str
        Metric groups to compute and report.
    plots : list of str or "all"
        Figure groups for the "plots" output (see PLOT_GROUPS).
    plot_format : "pdf" | "png" | "svg"
        "pdf" puts every figure in one file.
    osim : str, optional
        The .osim the model was built from. Gives the .mot the exact OpenSim
        coordinate names and units; without it the "q_" prefix is stripped.
    cycle : "auto" | "half" | "full"
        Whether the solved window is half a stride (mirrored to complete it)
        or a full stride. "auto" reads the periodicity constraint.
    mot_strides : int, optional
        Number of strides in the OpenSim files (default 1 for periodic
        problems). `mot_duration` (s) instead sets it from a duration.
    mirror_negate : list of str
        Coordinates whose sign flips under the left/right mirror (3D
        out-of-plane coordinates such as pelvis list/rotation).
    full_cycle, n_cycles : deprecated
        Former names: full_cycle=False writes only the solved window;
        n_cycles = mot_strides.
    track_bodies : list of str, optional
        Bodies whose origin trajectories are reported (e.g. ["pelvis"]).
    leg_length : float, optional
        Leg length in m, for the Froude number and relative stride length.
    load_frac : float
        A contact is loaded above this fraction of body weight (default 5 %).
    half_cycle : bool, optional
        Former name of cycle ("half" = True, "full" = False).
    custom_metrics : dict, optional
        {group_name: fn(data, opts) -> dict} added to this call only.
    animation_format : "html" | "gif" | "mp4"
    animation_kwargs : dict, optional
        Passed to save_animation (slowdown, fps, dpi, and plot_stick_figure kwargs).
    verbose : "brief" | "full" | "none"
        Terminal output; the report file always holds everything.
    limbs : dict, optional
        {limb: [contact names]} for the per-limb gait metrics and plots.
        Default: inferred from the body tree (see data.limb_groups).
    tracking : True or dict, optional
        Compare with experimental IK / GRF (see biosym.results.tracking):
        True reads IK_file / grf_file from the setup; a dict may give
        ik_file, grf_file, trials, yaml_path, coordinates, grf_columns,
        ik_units.
    constants : dict, optional
        dict(names=[...], initial=[...], final=[...]) for problems that
        optimise model constants; reported as a table.

    Returns
    -------
    dict with "metrics", "files", "warnings", "summary" and "data" (the
    ResultData, for further custom analysis).
    """
    outputs = list(OUTPUTS) if outputs in ("all", None) else \
        ([outputs] if isinstance(outputs, str) else list(outputs))
    unknown = [o for o in outputs if o not in OUTPUTS]
    if unknown:
        raise ValueError(f"unknown outputs {unknown}; choose from {OUTPUTS}")

    settings = getattr(ocp, "settings", {}) or {}
    if path is None:
        f = (settings.get("settings", {}) or {}).get("output", {}) or {}
        path = f.get("file") or "results"
    stem = os.path.splitext(os.path.expanduser(str(path)))[0]
    os.makedirs(os.path.dirname(os.path.abspath(stem)) or ".", exist_ok=True)

    cyc = str(cycle).lower() if cycle is not None else "auto"
    if cyc not in ("auto", "half", "full"):
        raise ValueError(f"cycle must be 'auto', 'half' or 'full', not {cycle!r}")
    if half_cycle is None and cyc != "auto":
        half_cycle = cyc == "half"
    plot_list = list(PLOT_GROUPS) if plots in ("all", None, True) else list(plots or ())
    data = collect(ocp, solution, title=title, track_bodies=track_bodies, osim_file=osim,
                   load_frac=load_frac, half_cycle=half_cycle, limbs=limbs,
                   stick="plots" in outputs and "stick" in plot_list)
    # IPOPT iteration log (settings.enable_logging), for the "iterations"
    # output and the "convergence" plot group.
    data.iterations = _iteration_frame(ocp)
    data.tracking = None
    if tracking:
        from .tracking import build_tracking
        data.tracking = _try(lambda: build_tracking(data, settings, tracking), data, "tracking")
    data.constants = constants
    groups = resolve_groups(metrics)
    if custom_metrics:
        groups += [g for g in custom_metrics if g not in groups]
    met = compute(data, groups, dict(leg_length=leg_length), custom_metrics)
    data.metrics = met

    files = {}
    strides = _strides(data, met, mot_strides, mot_duration, full_cycle, n_cycles)
    if "mot" in outputs:
        p, unmapped = write_coordinates_mot(f"{stem}.mot", data, data.osim_file,
                                            full=strides > 0, n_cycles=max(strides, 1),
                                            mirror_negate=mirror_negate)
        files["mot"] = p
        if unmapped:
            data.warnings.append(f"not found in the .osim, written under biosym names: "
                                 f"{', '.join(unmapped)}")
        elif not data.osim_file:
            data.warnings.append("no .osim given: .mot columns use biosym names without "
                                 "'q_'; pass osim= so multi-coordinate joints get OpenSim names")
    if "grf" in outputs:
        if data.contact_force is None:
            data.warnings.append("grf requested but the model has no contact forces")
        else:
            files["grf"] = list(write_grf(stem, data, full=strides > 0, n_cycles=max(strides, 1),
                                          mirror_negate=mirror_negate))
    if "timeseries" in outputs:
        files["timeseries"] = write_csv(f"{stem}_timeseries.csv", timeseries(data))
    if "plots" in outputs:
        written = save_plots(data, stem, plots, plot_format, title=title)
        if written:
            files["plots"] = written if len(written) > 1 else written[0]
    if "iterations" in outputs:
        df = data.iterations
        if df is None:
            data.warnings.append("iterations requested but nothing was logged "
                                 "(set settings.enable_logging: true)")
        else:
            files["iterations"] = f"{stem}_iterations.csv"
            df.to_csv(files["iterations"], index=False)
    if "animation" in outputs:
        akw = dict(animation_kwargs or {})
        akw.setdefault("title", title)
        p = _try(lambda: save_animation(ocp.model, solution, f"{stem}.{animation_format}",
                                        **akw), data, "animation")
        if p:
            files["animation"] = p

    problem = dict(
        solver_settings=summarize_settings(data.solver_settings),
        bounds=summarize_settings({k: v for k, v in (settings.get("bounds") or {}).items()
                                   if k not in ("min", "max", "global_min", "global_max")}),
        initial_guess=summarize_settings(settings.get("initial_guess")),
        objectives=[dict(name=r["name"], weight=r["weight"], args=r["args"])
                    for r in data.objectives],
        constraints=[dict(name=r["name"], rows=int(r["g"].size), args=r["args"])
                     for r in data.constraints])

    # The pickle and the summary are written last so the file list is complete.
    planned = dict(files)
    if "report" in outputs:
        planned["report"] = f"{stem}_report.txt"
    if "summary" in outputs:
        planned["summary"] = f"{stem}_summary.json"
    if "solution" in outputs:
        planned["solution"] = f"{stem}_solution.pkl"
    summary = dict(title=title, created=data.created, model=data.model_name,
                   osim=data.osim_file, problem=problem, metrics=met,
                   warnings=list(data.warnings), files=planned)

    if "report" in outputs:
        with open(planned["report"], "w", encoding="utf-8") as f:
            f.write(report_text(data, met, problem, planned))
    if "summary" in outputs:
        write_json(planned["summary"], summary)
    if "solution" in outputs:
        _try(lambda: write_pickle(planned["solution"], solution,
                                  summarize_settings(settings), summary), data, "solution")
    files = planned

    if verbose and str(verbose).lower() != "none":
        if str(verbose).lower() == "full" and "report" in outputs:
            with open(files["report"], encoding="utf-8") as f:
                print(f.read())
        else:
            print(brief_text(data, met, files))
    return dict(metrics=met, files=files, warnings=list(data.warnings), summary=summary,
                data=data)


def report_from_file(path, yaml_path, out=None, force_rebuild=False, **kwargs):
    """Re-run save_results on a saved solution without re-solving.

    `yaml_path` rebuilds the Collocation (model, objectives, constraints,
    bounds) so every metric can be evaluated; `out` defaults to the stem the
    solution was saved under.
    """
    from collections import namedtuple

    from biosym.ocp import collocation
    blob = load_results(path)
    states, globals_ = blob["solution"]
    Solution = namedtuple("Solution", ["states", "globals", "info", "objective_values",
                                       "constraint_values"])
    sol = Solution(states, globals_, blob.get("info") or {}, blob.get("objective_values"),
                   blob.get("constraint_values"))
    ocp = collocation.Collocation(yaml_path, force_rebuild=force_rebuild)
    if out is None:
        out = str(path)
        for suf in ("_solution.pkl", ".pkl"):
            if out.endswith(suf):
                out = out[: -len(suf)]
                break
    return save_results(ocp, sol, out, **kwargs)


def _strides(data, met, mot_strides, mot_duration, full_cycle, n_cycles):
    """Strides for the OpenSim files; 0 = the window as solved."""
    if data.is_static or not getattr(data, "periodic", False):
        return 0
    if mot_duration:
        T = (met.get("timing") or {}).get("cycle_duration_s")
        if T:
            import math
            return max(1, math.ceil(float(mot_duration) / T - 1e-9))
    if mot_strides:
        return max(1, int(mot_strides))
    if full_cycle is False:
        return 0
    return max(1, int(n_cycles or 1))


def _iteration_frame(ocp):
    """The iteration logger's table, or None when logging was off or empty."""
    logger = getattr(ocp, "iteration_logger", None)
    if logger is None:
        return None
    try:
        df = logger.get_dataframe()
    except Exception:
        return None
    return None if df is None or df.empty else df


def _try(fn, data, what):
    try:
        return fn()
    except Exception as exc:
        data.warnings.append(f"{what} not written: {type(exc).__name__}: {exc}")
        return None
