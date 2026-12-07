"""
Metrics computed from a ResultData.

Each group is one function `fn(data, opts) -> dict` registered under a name.
`compute(data, groups, opts)` runs the requested groups and returns
{group: dict}. Every value is a plain float / int / str / list / dict, so the
result goes straight into JSON.

Adding a metric
---------------

.. code-block:: python

    from biosym.results import register_metric

    @register_metric("pelvis_drop")
    def pelvis_drop(data, opts):
        y = data.q[:, data.coord_names.index("q_pelvis_ty")]
        return {"drop_m": float(y.max() - y.min())}

then `save_results(..., metrics=["all", "pelvis_drop"])`, or pass
`custom_metrics={"pelvis_drop": fn}` for a one-off. Custom groups appear in the
report as a generic key/value table and in the JSON under their name.

Half-cycle windows
------------------
A half-stride solution (periodicity with left/right symmetry) stores half a
cycle; the other half is the mirror image. Every per-coordinate, per-actuator
and per-contact statistic below is taken over the FULL cycle (window plus its
mirror), so right and left report the same, correct values. Ranges of motion
from the window alone would be wrong: a joint's full-cycle range is the
union of what its own side and its partner did in the window.

Groups and what they need
-------------------------

.. code-block:: text

  solver       always available (final IPOPT infeasibilities need logging)
  objectives   always available
  constraints  always available
  binding      always available: what limits the solution (active
               constraints, bounds, saturated actuators, passive limits)
  timing       trajectory problems (dur)
  kinematics   always available
  symmetry     left/right pairs in the coordinate names
  kinetics     actuator controls / generalized forces
  energetics   generalized forces and velocities, trajectory problems
  contacts     a contact model
  gait         contacts + forward travel (trajectory problems); per limb
  bodies       track_bodies=[...]
  muscles      muscle activations
  tracking     experimental data (save_results(tracking=...))
  constants    tunable constants (save_results(constants=...))
"""

from __future__ import annotations

import numpy as np

from .data import cycle_rows, lr_pairs, mirror_index, safe

#: How every reported number is obtained. Printed at the end of the report
#: (for the groups present) and kept here as the single reference.
DEFINITIONS = {
    "general": """
        Per-node quantities are evaluated at the collocation nodes of the solved window.
        Half-stride windows (periodicity with left/right symmetry): statistics are over the
        full stride = window followed by its mirror image (each left/right pair swapped), so
        a right-side value includes what its left partner did in the window.
        Time integrals use the backward-Euler rule of the dynamics: h * sum over nodes 1..N,
        with the implicit closing node N (= mirrored node 0) included on periodic grids.
        "% BW" = percent of body weight (total model mass * g).""",
    "solver": """
        status/obj_val from IPOPT's info dict. final_inf_pr / final_inf_du / final_mu and
        last_logged_iteration: last row of the iteration log (logged every
        iteration_log_interval iterations, so the true final iteration may be later).
        overall_nlp_error = max(final_inf_pr, final_inf_du) (unscaled).""",
    "objectives": """
        raw = the term's function evaluated at the solution; weighted = weight * raw;
        share = weighted / sum of weighted terms.""",
    "constraints": """
        g = constraint residual rows at the solution, bounds cl <= g <= cu from the problem.
        max viol = max(0, cl - g, g - cu) over the rows; max |g| = largest residual magnitude;
        min margin = smallest distance of an inequality row to its finite bound; a row is
        active when that distance is below 1e-6.""",
    "binding": """
        Summary of limits reached: active inequality rows, coordinates within 0.1 % of their
        range from a bound, actuators above 99 % of their control bound, joints whose passive
        range-limit moment (peak over the stride) exceeds 30 % of the peak actuator moment.""",
    "timing": """
        travel = forward translation from node 0 to the closing node; displacement speed =
        travel / dur; cycle = 2 * dur for a half-stride window, else dur.""",
    "kinematics": """
        min / max / range / mean per coordinate over the (full) stride; rotations in degrees,
        translations in metres. The forward translation uses the window only (it accumulates).
        peak speed = max |qd|. bound margin = smallest distance to a bound / range width.""",
    "symmetry": """
        Static: right minus left value. Trajectory: ranges of motion and the phase shift (% of
        the series) maximising the circular correlation of right and left. On a half-stride
        window the sides are symmetric by construction.""",
    "kinetics": """
        peak / rms |u| per actuator over the stride; for torque actuators the generalized force
        is u * strength (optimal_force). Coordinate forces = actuator generalized force on that
        coordinate (N.m or N), peak and rms over the stride; static: the value at the node.
        Passive = model passive joint moments (range-limit exponential, damping, spring) at
        the same nodes; limit/act = peak passive limit moment / peak actuator moment.""",
    "energetics": """
        joint power = actuator generalized force * qd per node (W); positive / negative work =
        backward-Euler integral of the positive / negative parts summed over coordinates, over
        the window; *_per_cycle = that times the windows per stride. CoT = work / (m g travel),
        mechanical, not metabolic.""",
    "contacts": """
        Forces from the contact model at each node (per contact geometry where available).
        loaded = vertical force > load_frac * BW (default 5 % BW). duty = loaded fraction of the stride; peak /
        mean % BW over the stride. friction ratio = |horizontal force| / vertical force on
        loaded nodes; cone = ratio / mu. slip = horizontal speed of the contact point between
        consecutive loaded nodes. touchdown = first loaded node after an unloaded one (node
        index over the stride). Load per limb = mean over the stride of the limb's summed
        vertical force. Impulse check: mean vertical force over the window = BW.""",
    "gait": """
        Limb in stance when any of its contacts is loaded. duty = stance fraction of the
        stride; touchdown / liftoff = start / end of its longest stance (% of stride);
        stances = number of separate stance periods per stride (>1: the limb lifts and
        replaces within a stride). Limb phase (Hildebrand) = fraction of the stride by which
        the forefoot touchdown follows the ipsilateral hindfoot touchdown. Froude =
        v^2 / (g * leg_length); relative cycle length = stride length / leg length.""",
    "muscles": """
        activation peak / mean over the window; fiber and tendon forces from the actuator
        model's muscle_equations at each node (N).""",
    "tracking": """
        Experimental cycles: heel-strike segmented and averaged (segment_gait_averages),
        resampled to the simulated nodes; angles in degrees, GRF per side in % BW. RMSE,
        mean absolute error, max error, R^2 = 1 - SS_res/SS_tot and Pearson r per series.""",
    "constants": """
        Tunable constants before and after the optimization; change % = (final - initial) /
        initial.""",
}

#: Residual above this is a violated constraint.
VIOLATION_TOL = 1e-6
#: An inequality row within this of a finite bound is active.
ACTIVE_TOL = 1e-6
#: A coordinate within this fraction of its range from a bound is "at bound".
BOUND_FRAC = 1e-3
#: |control| above this fraction of its bound counts as saturated.
SATURATION_FRAC = 0.99
#: Friction ratio |Ft|/(mu Fn) above this is flagged. Smoothed friction laws
#: overshoot mu*Fn slightly by construction, so exactly 1 would flag noise.
CONE_TOL = 1.02
#: Loaded contact moving faster than this fraction of the speed is sliding.
SLIP_FRAC = 0.2
#: Allowed deviation of the window-mean contact force from body weight.
IMPULSE_TOL = 0.05
#: Passive range-limit moment above this fraction of the active moment is
#: reported as "held by the joint limit".
LIMIT_SHARE = 0.3

REGISTRY = {}
DEFAULT_GROUPS = ("solver", "objectives", "constraints", "binding", "timing", "kinematics",
                  "symmetry", "kinetics", "energetics", "contacts", "gait",
                  "bodies", "muscles", "tracking", "constants")


def register_metric(name):
    """Decorator: register fn(data, opts) -> dict as a metric group."""
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


def resolve_groups(metrics):
    if metrics in (None, "all", True):
        return list(DEFAULT_GROUPS)
    metrics = [metrics] if isinstance(metrics, str) else list(metrics)
    out = []
    for m in metrics:
        if m == "all":
            out += [g for g in DEFAULT_GROUPS if g not in out]
        elif m not in out:
            out.append(m)
    return out


def compute(data, groups, opts=None, custom=None):
    """{group: dict} for the requested groups. Unavailable groups are skipped;
    a group that raises records the error instead of stopping the rest.
    'binding' is computed last because it summarises the others."""
    opts = dict(opts or {})
    reg = dict(REGISTRY)
    reg.update(custom or {})
    order = [g for g in groups if g != "binding"] + (["binding"] if "binding" in groups else [])
    out = {}
    for g in order:
        fn = reg.get(g)
        if fn is None:
            data.warnings.append(f"unknown metric group '{g}' (available: {sorted(reg)})")
            continue
        try:
            r = fn(data, opts) if g != "binding" else fn(data, opts, out)
        except Exception as exc:                         # never lose the report
            r = {"error": f"{type(exc).__name__}: {exc}"}
        if r:
            out[g] = r
    return {g: out[g] for g in groups if g in out}


# ======================================================================
# helpers
# ======================================================================
def display(data, i, v):
    """Native units: degrees for rotations, metres for translations."""
    return np.degrees(v) if data.coord_kind[i] == "rot" else v


def unit(data, i):
    return "deg" if data.coord_kind[i] == "rot" else "m"


def interval_sum(y, h):
    """Backward-Euler integral: h * sum of nodes 1..n-1 (the rule the dynamics
    use). Pass the array through close_window() first on periodic grids."""
    y = np.asarray(y, dtype=float)
    return float(h * y[1:].sum()) if y.shape[0] > 1 else 0.0


def close_window(data, Y):
    """Append the implicit node N (copy of node 0, left/right swapped on a
    half-cycle) when the grid has one, so interval_sum covers all N
    intervals of the window. Y is per node with coordinates in axis 1."""
    if not getattr(data, "extra_node", False) or Y is None or Y.shape[0] < 1:
        return Y
    perm = mirror_index(data.coord_names) if data.half_cycle else list(range(Y.shape[1]))
    return np.concatenate([Y, Y[:1][:, perm]])


def forward_index(data):
    """Root forward translation: first translational coordinate whose motion
    is horizontal, picked by name (_tx) or else the largest net travel."""
    trans = [i for i, k in enumerate(data.coord_kind) if k == "trans"]
    if not trans:
        return None
    named = [i for i in trans if data.coord_names[i].endswith("_tx")]
    if named:
        return named[0]
    net = [abs(data.q[-1, i] - data.q[0, i]) for i in trans]
    return trans[int(np.argmax(net))]


def travel(data):
    i = forward_index(data)
    if i is None or data.is_static:
        return None
    d = float(data.q[-1, i] - data.q[0, i])
    if getattr(data, "extra_node", False) and data.qd is not None and data.h:
        # Last step to the implicit node N (the periodic copy of node 0):
        # backward Euler, q_N - q_{N-1} = h * qd_N = h * qd_0.
        d += data.h * float(data.qd[0, i])
    return d


def cycles_per_window(data):
    return 0.5 if getattr(data, "half_cycle", False) else 1.0


# ======================================================================
# groups
# ======================================================================
@register_metric("solver")
def solver(data, opts):
    s = dict(status=data.status, status_msg=data.status_msg, converged=bool(data.converged),
             n_variables=data.n_variables, n_constraints=data.n_constraints)
    s.update(data.solver)
    tol = safe(lambda: float(data.solver_settings.get("tol")))
    if tol is not None:
        s["tol"] = tol
    # IPOPT's own final infeasibilities are not in the info dict; the last
    # row of the iteration log has them (settings.enable_logging).
    df = getattr(data, "iterations", None)
    if df is not None and len(df):
        last = df.iloc[-1]
        for src, dst in (("iteration", "last_logged_iteration"), ("IPOPT_inf_pr", "final_inf_pr"),
                         ("IPOPT_inf_du", "final_inf_du"), ("IPOPT_mu", "final_mu"),
                         ("IPOPT_objective", "final_logged_objective")):
            if src in df.columns:
                v = safe(lambda src=src: float(last[src]))
                if v is not None:
                    s[dst] = int(v) if dst == "last_logged_iteration" else v
        if "final_inf_pr" in s and "final_inf_du" in s:
            s["overall_nlp_error"] = max(s["final_inf_pr"], s["final_inf_du"])
    if not data.converged:
        data.warnings.append(f"solver did not converge (status {data.status}: {data.status_msg})")
    return s


@register_metric("objectives")
def objectives(data, opts):
    rows = data.objectives
    total = float(np.nansum([r["weighted"] for r in rows])) if rows else 0.0
    terms = {}
    for r in rows:
        terms[r["name"]] = dict(weight=r["weight"], raw=r["raw"], weighted=r["weighted"],
                                share=(r["weighted"] / total) if total else None)
    out = dict(total=total, terms=terms)
    # An objective at or below tol cannot be resolved by the solver: it stops
    # before the cost has said anything (IPOPT tests the scaled problem).
    tol = safe(lambda: float(data.solver_settings.get("tol")))
    scale = safe(lambda: float(data.solver_settings.get("obj_scaling_factor", 1.0)), 1.0) or 1.0
    if tol and total * scale < 100 * tol:
        out["below_tol"] = True
        data.warnings.append(f"scaled objective ({total*scale:.2e}) is within 100x of tol "
                             f"({tol:.1e}): rescale the objective or set obj_scaling_factor")
    return out


@register_metric("constraints")
def constraints(data, opts):
    terms, worst_all, violated = {}, 0.0, []
    for r in data.constraints:
        g, cl, cu = r["g"], r["cl"], r["cu"]
        if cl is None:
            viol = np.abs(g)
            equality = True
        else:
            viol = np.maximum(0.0, np.maximum(cl - g, g - cu))
            equality = bool(np.allclose(cl, cu))
        worst = float(viol.max()) if viol.size else 0.0
        worst_all = max(worst_all, worst)
        t = dict(rows=int(g.size), weight=r.get("weight"), bounds=_bound_kind(cl, cu),
                 max_violation=worst, max_abs=float(np.abs(g).max()) if g.size else 0.0)
        if not equality and g.size:
            to_lo = np.where(cl > -1e19, g - cl, np.inf)
            to_hi = np.where(cu < 1e19, cu - g, np.inf)
            dist = np.minimum(to_lo, to_hi)
            act = np.where(np.abs(dist) < ACTIVE_TOL)[0]
            t.update(min_margin=float(dist.min()), n_active=int(act.size),
                     active_rows=[int(i) for i in act[:50]])
        # A constraint can describe its own residuals in physical units by
        # providing describe(g) -> str; nothing here knows any constraint.
        inst = r.get("instance")
        if inst is not None and callable(getattr(inst, "describe", None)):
            desc = safe(lambda inst=inst, g=g: inst.describe(g))
            if desc:
                t["describe"] = str(desc)
        if r.get("args"):
            t["args"] = r["args"]
        if worst > VIOLATION_TOL:
            violated.append(r["name"])
        terms[r["name"]] = t
    if violated:
        data.warnings.append(f"violated constraints: {', '.join(violated)}")
    return dict(max_violation=worst_all, violated=violated, terms=terms)


def _bound_kind(cl, cu):
    if cl is None or cu is None:
        return "g == 0"
    big = 1e19
    lo_free, hi_free = bool(np.all(cl <= -big)), bool(np.all(cu >= big))
    if lo_free and hi_free:
        return "free"
    if hi_free:
        return f"g >= {cl.min():g}"
    if lo_free:
        return f"g <= {cu.max():g}"
    if np.allclose(cl, cu):
        return f"g == {cl.flat[0]:g}"
    return f"{cl.min():g} <= g <= {cu.max():g}"


@register_metric("timing")
def timing(data, opts):
    if data.is_static:
        return None
    from .writers import window_kind
    out = dict(window=window_kind(data), nodes=data.n, duration_s=data.dur,
               node_interval_s=data.h, prescribed_speed=data.speed,
               half_cycle=bool(data.half_cycle), periodic=bool(data.periodic))
    d = travel(data)
    if d is not None and data.dur:
        out["travel_m"] = d
        # Two speeds: displacement / duration, and the mean forward velocity
        # over all nodes. They differ slightly under backward Euler (the
        # displacement integrates nodes 1..N-1 only), and the speed
        # constraint may use either -- the check passes if either matches.
        out["displacement_speed"] = d / data.dur
        i = forward_index(data)
        if data.qd is not None and i is not None:
            out["mean_forward_velocity"] = float(np.mean(data.qd[:, i]))
        if data.speed:
            cands = [v for v in (out["displacement_speed"], out.get("mean_forward_velocity"))
                     if v is not None]
            mism = min(100 * abs(v - data.speed) / abs(data.speed) for v in cands)
            out["speed_mismatch_pct"] = float(mism)
            if mism > 1.0:
                data.warnings.append(f"achieved speed differs from the prescribed speed "
                                     f"by {mism:.1f} %")
    k = 2.0 if data.half_cycle else 1.0
    out["cycle_duration_s"] = data.dur * k if data.dur else None
    if d is not None:
        out["cycle_length_m"] = abs(d) * k
    if out.get("cycle_duration_s"):
        out["cycle_frequency_hz"] = 1.0 / out["cycle_duration_s"]
    return out


def _bound_hits(data):
    """{coordinate: 'lower'|'upper'|'both'} for coordinates touching a bound,
    plus the fraction of window nodes at it."""
    out = {}
    if data.q_bounds is None:
        return out
    for i, n in enumerate(data.coord_names):
        lo, up = data.q_bounds[0][:, i], data.q_bounds[1][:, i]
        span = up - lo
        ok = np.isfinite(span) & (span > 1e-6)          # skip pinned coordinates
        if not ok.any():
            continue
        q = data.q[:, i]
        at_lo = ok & ((q - lo) < BOUND_FRAC * span)
        at_up = ok & ((up - q) < BOUND_FRAC * span)
        if at_lo.any() or at_up.any():
            side = "both" if at_lo.any() and at_up.any() else ("lower" if at_lo.any() else "upper")
            out[n] = dict(side=side, node_fraction=float((at_lo | at_up)[ok].mean()))
    return out


@register_metric("kinematics")
def kinematics(data, opts):
    coords = {}
    at_q, at_qd = [], []
    Qc = cycle_rows(data, data.q, data.coord_names)
    Vc = cycle_rows(data, data.qd, data.coord_names) if data.qd is not None else None
    i_fwd = forward_index(data)
    hits = _bound_hits(data)
    for i, n in enumerate(data.coord_names):
        # Forward translation accumulates; its window range is the meaningful one.
        col = data.q[:, i] if i == i_fwd else Qc[:, i]
        v = display(data, i, col)
        c = dict(unit=unit(data, i), min=float(v.min()), max=float(v.max()),
                 mean=float(v.mean()), range=float(v.max() - v.min()))
        if Vc is not None and not data.is_static:
            c["peak_speed"] = float(np.abs(display(data, i, Vc[:, i])).max())
        if data.q_bounds is not None:
            lo, up = data.q_bounds[0][:, i], data.q_bounds[1][:, i]
            span = up - lo
            ok = np.isfinite(span) & (span > 1e-6)
            if ok.any():
                m = np.minimum(data.q[:, i] - lo, up - data.q[:, i])[ok] / span[ok]
                c["bound_margin_frac"] = float(m.min())
                c["bounds"] = [float(display(data, i, lo[ok].min())),
                               float(display(data, i, up[ok].max()))]
        if n in hits:
            at_q.append(n)
            c["at_bound"] = hits[n]["side"]
        if data.qd_bounds is not None and data.qd is not None and not data.is_static:
            lo, up = data.qd_bounds[0][:, i], data.qd_bounds[1][:, i]
            span = up - lo
            ok = np.isfinite(span) & (span > 1e-6)
            if ok.any():
                m = np.minimum(data.qd[:, i] - lo, up - data.qd[:, i])[ok] / span[ok]
                if m.min() < BOUND_FRAC:
                    at_qd.append(n)
        coords[n] = c
    if at_q:
        data.warnings.append(f"coordinates at their bounds (the range of motion, not "
                             f"the cost, sets these): {', '.join(at_q)}")
    if at_qd:
        data.warnings.append(f"velocities at their bounds: {', '.join(at_qd)}")
    out = dict(coordinates=coords, at_position_bound=at_q, at_velocity_bound=at_qd)
    if data.half_cycle and not data.is_static:
        out["over"] = "full cycle (window + mirrored half)"
    return out


@register_metric("symmetry")
def symmetry(data, opts):
    pairs = lr_pairs(data.coord_names)
    if not pairs:
        return None
    out, worst = {}, 0.0
    if data.half_cycle and not data.is_static:
        # Symmetric by construction: the mirror maps each side onto the other.
        # What is informative is the phase: the time shift between partners.
        Q = cycle_rows(data, data.q, data.coord_names)
        for disp, ir, il in pairs:
            r, l_ = display(data, ir, Q[:, ir]), display(data, il, Q[:, il])
            out[disp] = dict(rom=float(np.ptp(r)), unit=unit(data, ir),
                             phase_shift_pct=_phase_shift(r, l_))
        return dict(pairs=out, note="half-cycle window: left/right symmetric by construction; "
                    "ranges are full-cycle, phase shift ~50 % is expected")
    for disp, ir, il in pairs:
        r = display(data, ir, data.q[:, ir])
        l_ = display(data, il, data.q[:, il])
        if data.is_static:
            diff = float(r[0] - l_[0])
            out[disp] = dict(right=float(r[0]), left=float(l_[0]), diff=diff, unit=unit(data, ir))
        else:
            diff = float((r.max() - r.min()) - (l_.max() - l_.min()))
            out[disp] = dict(rom_right=float(r.max() - r.min()),
                             rom_left=float(l_.max() - l_.min()),
                             rom_diff=diff, unit=unit(data, ir),
                             phase_shift_pct=_phase_shift(r, l_))
        if data.coord_kind[ir] == "rot":
            worst = max(worst, abs(diff))
    return dict(pairs=out, max_abs_diff_deg=worst)


def _phase_shift(a, b):
    """Shift (% of the series) maximising the circular correlation of a and b."""
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    if a.size < 3 or not np.any(a) or not np.any(b):
        return None
    c = [np.dot(a, np.roll(b, -k)) for k in range(a.size)]
    return float(100.0 * int(np.argmax(c)) / a.size)


def _actuator_coord_map(data):
    """{actuator index: coordinate index} by name (hip_r_act -> q_hip_r_rz)."""
    out = {}
    if not data.actuator_names:
        return out
    bases = [n[2:] if n.startswith("q_") else n for n in data.coord_names]
    for j, a in enumerate(data.actuator_names):
        stem = a
        for suf in ("_act", "_actuator", "_torque", "_motor"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        hits = [i for i, b in enumerate(bases) if b == stem or b.startswith(stem + "_")]
        if len(hits) == 1:
            out[j] = hits[0]
    return out


@register_metric("kinetics")
def kinetics(data, opts):
    if data.controls is None:
        return None
    U = cycle_rows(data, data.controls, data.actuator_names)
    out = dict(actuators={})
    sat = []
    for j, n in enumerate(data.actuator_names):
        u = U[:, j]
        a = dict(peak_control=float(np.abs(u).max()), rms_control=float(np.sqrt(np.mean(u ** 2))))
        if data.optimal_force is not None and j < data.optimal_force.size:
            a["strength"] = float(data.optimal_force[j])
            a["peak_force"] = float(np.abs(u).max() * data.optimal_force[j])
        if data.control_bounds is not None and j < data.control_bounds[1].size:
            bmax = max(abs(data.control_bounds[0][j]), abs(data.control_bounds[1][j]))
            if np.isfinite(bmax) and bmax > 0:
                a["peak_fraction_of_bound"] = float(np.abs(u).max() / bmax)
                if np.abs(u).max() > SATURATION_FRAC * bmax:
                    sat.append(n)
        out["actuators"][n] = a
    out["saturated"] = sat
    if sat:
        data.warnings.append(f"saturated actuators (strength-limited): {', '.join(sat)}")
    GF = cycle_rows(data, data.gen_force, data.coord_names) if data.gen_force is not None else None
    if GF is not None:
        out["coordinates"] = {n: dict(peak=float(np.abs(GF[:, i]).max()),
                                      rms=float(np.sqrt(np.mean(GF[:, i] ** 2))))
                              for i, n in enumerate(data.coord_names)
                              if np.abs(GF[:, i]).max() > 0}
    if data.passive is not None:
        P = {k: cycle_rows(data, v, data.coord_names) for k, v in data.passive.items()}
        pas, held = {}, []
        for i, n in enumerate(data.coord_names):
            pk = float(np.abs(P["total"][:, i]).max())
            if pk <= 0:
                continue
            e = dict(peak=pk)
            for term, arr in P.items():
                if term != "total":
                    e[f"peak_{term}"] = float(np.abs(arr[:, i]).max())
            if GF is not None:
                act = float(np.abs(GF[:, i]).max())
                e["peak_active"] = act
                lim = max(e.get("peak_exp", 0.0), e.get("peak_limit", 0.0))
                if act > 0 and lim > LIMIT_SHARE * act:
                    e["limit_share"] = lim / act
                    held.append(n)
            pas[n] = e
        out["passive"] = pas
        out["held_by_joint_limit"] = held
    return out


@register_metric("energetics")
def energetics(data, opts):
    if data.is_static or data.gen_force is None or data.qd is None or not data.h:
        return None
    P = close_window(data, data.gen_force * data.qd)   # (n[+1], nq) actuator power
    pos = interval_sum(np.clip(P, 0, None).sum(axis=1), data.h)
    neg = interval_sum(np.clip(-P, 0, None).sum(axis=1), data.h)
    k = 1.0 / cycles_per_window(data)
    out = dict(positive_work_J=pos, negative_work_J=neg, absolute_work_J=pos + neg,
               net_work_J=pos - neg, mean_positive_power_W=pos / data.dur if data.dur else None,
               positive_work_per_cycle_J=pos * k, absolute_work_per_cycle_J=(pos + neg) * k)
    # Per coordinate over the full cycle: each side's own window work plus
    # what its partner did (the mirrored half).
    perm = mirror_index(data.coord_names) if data.half_cycle else None
    per = {}
    for i, n in enumerate(data.coord_names):
        w = interval_sum(np.clip(P[:, i], 0, None), data.h)
        if perm is not None:
            w += interval_sum(np.clip(P[:, perm[i]], 0, None), data.h)
        per[n] = w
    out["positive_work_by_coordinate_per_cycle_J"] = {k_: v for k_, v in per.items() if v > 0}
    if data.passive is not None:
        Pp = close_window(data, data.passive["total"] * data.qd)
        out["passive_net_work_J"] = interval_sum(Pp.sum(axis=1), data.h)
    d = travel(data)
    if d is not None and abs(d) > 0:
        out["cost_of_transport_positive"] = pos / (data.weight * abs(d))
        out["cost_of_transport_absolute"] = (pos + neg) / (data.weight * abs(d))
    return out


def cycle_loaded(data, loaded):
    """Loaded flags over the full cycle. On a half-cycle window the second
    half is the mirror image: contact c then does what its left/right partner
    did in the window. Otherwise the window itself."""
    if not data.half_cycle or data.is_static:
        return loaded
    perm = mirror_index(list(data.contact_names))
    return np.concatenate([loaded, loaded[:, perm]])


def _contact_arrays(data):
    F = data.contact_force
    up = data.up_sign
    Fv = up * F[:, :, data.vertical_axis]
    Fh = np.linalg.norm(F[:, :, data.horizontal_axes], axis=2)
    return F, Fv, Fh


@register_metric("contacts")
def contacts(data, opts):
    if data.contact_force is None:
        return None
    F, Fv, Fh = _contact_arrays(data)
    W = data.weight
    share = Fv / W
    loaded = share > data.load_frac
    cyc = cycle_loaded(data, loaded)      # full cycle on a half-cycle window
    share_c = cycle_rows(data, share, data.contact_names)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Friction ratio on loaded nodes only: in swing the force is the
        # contact law's smoothing residue, where |Ft|/Fn means nothing.
        ratio = np.where(loaded, Fh / Fv, np.nan)
    ratio_c = cycle_rows(data, ratio, data.contact_names)
    slip_c = None
    if not data.is_static and data.contact_pos is not None and data.h and data.n > 1:
        X = data.contact_pos[:, :, data.horizontal_axes]
        v = np.linalg.norm(np.diff(X, axis=0), axis=2) / data.h        # (n-1, c)
        both = loaded[1:] & loaded[:-1]
        slip_c = cycle_rows(data, np.where(both, v, np.nan), data.contact_names)
    out = dict(level=data.contact_level, model=data.contact_model_type, contacts={},
               duty_over="full cycle (window + mirrored half)" if data.half_cycle
               else "window")
    v_ref = abs(data.speed) if data.speed else None
    slips, cones = [], []
    for c, name in enumerate(data.contact_names):
        e = dict(body=data.contact_bodies[c], duty=float(cyc[:, c].mean()),
                 peak_pct_bw=float(100 * share_c[:, c].max()),
                 mean_pct_bw=float(100 * share_c[:, c].mean()))
        mu = data.contact_mu[c] if data.contact_mu is not None else np.nan
        if np.any(np.isfinite(ratio_c[:, c])):
            e["max_friction_ratio"] = float(np.nanmax(ratio_c[:, c]))
            if np.isfinite(mu) and mu > 0:
                e["max_cone"] = float(e["max_friction_ratio"] / mu)
                if e["max_cone"] > CONE_TOL:
                    cones.append(name)
        if slip_c is not None and np.any(np.isfinite(slip_c[:, c])):
            e["max_slip_speed"] = float(np.nanmax(slip_c[:, c]))
            if v_ref and e["max_slip_speed"] > SLIP_FRAC * v_ref:
                slips.append(name)
        if not data.is_static:
            # Touchdown: first loaded node after an unloaded one, over the
            # (full) cycle, so node numbers run 0 .. 2n-1 on a half cycle.
            lc = cyc[:, c]
            if lc.any() and not lc.all():
                e["touchdown_node"] = int(next(k for k in range(lc.size)
                                               if lc[k] and not lc[k - 1]))
        out["contacts"][name] = e
    tot = share.sum(axis=1)
    out["support_min_pct_bw"] = float(100 * tot.min())
    out["support_max_pct_bw"] = float(100 * tot.max())
    out["contacts_down_min"] = int(loaded.sum(axis=1).min())
    out["contacts_down_max"] = int(loaded.sum(axis=1).max())
    out["footfall"] = {n: "".join("#" if cyc[k, c] else "." for k in range(cyc.shape[0]))
                       for c, n in enumerate(data.contact_names)}
    # Fore/hind (or any limb) load split from the limb groups.
    if data.limbs:
        out["load_by_limb_pct_bw"] = {g["name"]: float(100 * share_c[:, g["contacts"]].sum(axis=1).mean())
                                      for g in data.limbs}
    # Force balance. Static: total contact force = body weight at the node.
    # Periodic: over the window the impulse must balance, i.e. the mean
    # vertical force (backward-Euler weights: node 0 excluded) equals BW.
    if data.is_static:
        out["vertical_force_pct_bw"] = float(100 * Fv[0].sum() / W)
        out["horizontal_force_pct_bw"] = float(100 * Fh[0].sum() / W)
        if abs(Fv[0].sum() / W - 1) > IMPULSE_TOL:
            data.warnings.append("static pose: contact forces do not carry body weight")
    elif data.periodic and data.n > 1:
        fv = float(Fv[1:].sum(axis=1).mean() / W)
        fh = F[1:].sum(axis=1)[:, data.horizontal_axes].mean(axis=0) / W
        out["mean_vertical_force_pct_bw"] = 100 * fv
        out["mean_horizontal_force_pct_bw"] = [float(100 * x) for x in fh]
        if abs(fv - 1) > IMPULSE_TOL or np.any(np.abs(fh) > IMPULSE_TOL):
            data.warnings.append("impulse does not balance over the periodic window: "
                                 "the reported contact forces are not the ones in the "
                                 "dynamics, or the window is not periodic")
    if tot.min() < 0.05 and not data.is_static:
        out["flight_phase"] = True
    if cones:
        data.warnings.append(f"contacts outside the friction cone: {', '.join(cones)}")
    if slips:
        data.warnings.append(f"contacts sliding while loaded (> {100*SLIP_FRAC:.0f} % "
                             f"of the speed): {', '.join(slips)}")
    return out


def limb_loaded(data):
    """(n_cycle, n_limbs) bool: a limb is in stance when any of its contacts
    is loaded. Over the full cycle on a half-cycle window."""
    _, Fv, _ = _contact_arrays(data)
    loaded = cycle_loaded(data, Fv / data.weight > data.load_frac)
    return np.stack([loaded[:, g["contacts"]].any(axis=1) for g in data.limbs], axis=1)


def _events(on):
    """(touchdown index, liftoff index) of the longest stance, circularly."""
    n = on.size
    if on.all() or not on.any():
        return None, None
    starts = [k for k in range(n) if on[k] and not on[k - 1]]
    best, best_len = None, -1
    for s in starts:
        L = 0
        while on[(s + L) % n] and L < n:
            L += 1
        if L > best_len:
            best, best_len = s, L
    return best, (best + best_len) % n


@register_metric("gait")
def gait(data, opts):
    if data.is_static or data.contact_force is None:
        return None
    _, Fv, _ = _contact_arrays(data)
    loaded = cycle_loaded(data, Fv / data.weight > data.load_frac)
    duty = [float(loaded[:, c].mean()) for c in range(loaded.shape[1]) if loaded[:, c].any()]
    out = dict(mean_duty_factor=float(np.mean(duty)) if duty else 0.0)
    if data.limbs:
        LL = limb_loaded(data)
        n = LL.shape[0]
        limbs = {}
        for j, g in enumerate(data.limbs):
            td, lo = _events(LL[:, j])
            limbs[g["name"]] = dict(
                contacts=[data.contact_names[c] for c in g["contacts"]], side=g["side"],
                duty=float(LL[:, j].mean()),
                touchdown_pct=None if td is None else float(100 * td / n),
                liftoff_pct=None if lo is None else float(100 * lo / n),
                stance_periods=int(sum(1 for k in range(n) if LL[k, j] and not LL[k - 1, j])))
        out["limbs"] = limbs
        out["mean_limb_duty_factor"] = float(np.mean([v["duty"] for v in limbs.values()]))
        order = sorted((v["touchdown_pct"], k) for k, v in limbs.items()
                       if v["touchdown_pct"] is not None)
        if order:
            out["footfall_sequence"] = [k for _, k in order]
        lp = _limb_phase(data, limbs)
        if lp is not None:
            out.update(lp)
        multi = [k for k, v in limbs.items() if v["stance_periods"] > 1]
        if multi:
            out["limbs_with_several_stances"] = multi
    d = travel(data)
    L = opts.get("leg_length")
    if d is not None and data.dur:
        v = d / data.dur
        k = 2.0 if data.half_cycle else 1.0
        if L:
            out["leg_length_m"] = float(L)
            out["froude_number"] = float(v ** 2 / (data.gravity * L))
            out["relative_cycle_length"] = float(abs(d) * k / L)
        else:
            out["note"] = "pass leg_length= for the Froude number and relative stride length"
    return out


def _limb_phase(data, limbs):
    """Hildebrand limb phase for a quadruped: the % of the cycle by which a
    forefoot's touchdown follows the ipsilateral hindfoot's. 'Hind' is the
    limb of each side attached closer to the root body (pelvis)."""
    by_side = {}
    for g in data.limbs:
        if g["side"] in ("r", "l") and g["depth"] is not None:
            by_side.setdefault(g["side"], []).append(g)
    if set(by_side) != {"r", "l"} or any(len(v) != 2 for v in by_side.values()):
        return None
    out = {}
    for side, gs in by_side.items():
        hind, fore = sorted(gs, key=lambda g: g["depth"])
        th, tf = limbs[hind["name"]]["touchdown_pct"], limbs[fore["name"]]["touchdown_pct"]
        if th is None or tf is None:
            return None
        out[side] = dict(hind=hind["name"], fore=fore["name"], limb_phase=((tf - th) % 100) / 100)
    ph = float(np.mean([v["limb_phase"] for v in out.values()]))
    kind = ("lateral sequence" if ph < 0.5 else "diagonal sequence")
    if abs(ph - 0.5) < 0.05:
        kind = "trot-like (diagonal pairs)"
    elif ph < 0.05 or ph > 0.95:
        kind = "pace-like (lateral pairs)"
    return dict(limb_phase=ph, limb_phase_by_side=out, sequence=kind,
                limb_phase_note="Hildebrand: fraction of the cycle a forefoot's touchdown "
                                "follows the ipsilateral hindfoot's; hind = limb attached "
                                "closer to the root body")


@register_metric("bodies")
def bodies(data, opts):
    if not data.track_bodies:
        return None
    out = {}
    ax_names = ("x", "y", "z")
    for b in data.track_bodies:
        X = data.body_pos[b]
        e = {}
        for a in range(3):
            v = X[:, a]
            if np.ptp(v) == 0 and v[0] == 0:
                continue
            e[ax_names[a]] = dict(min=float(v.min()), max=float(v.max()),
                                  mean=float(v.mean()), range=float(np.ptp(v)))
        e["vertical_axis"] = ax_names[data.vertical_axis]
        out[b] = e
    return out


@register_metric("muscles")
def muscles(data, opts):
    if data.activations is None:
        return None
    A = data.activations
    out = {n: dict(peak=float(A[:, i].max()), mean=float(A[:, i].mean()))
           for i, n in enumerate(data.activation_names)}
    F = getattr(data, "muscle_force", None)
    if F is not None:
        for i, n in enumerate(data.activation_names[:F.shape[1]]):
            out[n]["peak_fiber_force_N"] = float(np.abs(F[:, i]).max())
            if data.tendon_force is not None and i < data.tendon_force.shape[1]:
                out[n]["peak_tendon_force_N"] = float(np.abs(data.tendon_force[:, i]).max())
    return dict(activations=out, mean_activation=float(A.mean()))


@register_metric("tracking")
def tracking(data, opts):
    tr = getattr(data, "tracking", None)
    if not tr:
        return None
    from .tracking import tracking_errors
    return tracking_errors(tr)


@register_metric("constants")
def constants(data, opts):
    c = getattr(data, "constants", None)
    if not c:
        return None
    rows = {}
    for n, a, b in zip(c["names"], c["initial"], c["final"], strict=False):
        rows[str(n)] = dict(initial=float(a), final=float(b),
                            change_pct=float(100 * (b - a) / a) if a else None)
    return dict(values=rows)


def binding(data, opts, results):
    """What limits this solution: everything sitting on a limit it was given.
    Built from the other groups (computed before this one)."""
    out = {}
    con = results.get("constraints", {}).get("terms", {})
    act = {n: dict(n_active=t["n_active"], rows=t["rows"])
           for n, t in con.items() if t.get("n_active")}
    if act:
        out["active_inequality_constraints"] = act
    kin = results.get("kinematics", {})
    hits = {n: c["at_bound"] for n, c in kin.get("coordinates", {}).items() if c.get("at_bound")}
    if hits:
        out["coordinates_at_bounds"] = hits
    k = results.get("kinetics", {})
    if k.get("saturated"):
        out["saturated_actuators"] = k["saturated"]
    if k.get("held_by_joint_limit"):
        out["held_by_joint_limit"] = {n: round(k["passive"][n]["limit_share"], 2)
                                      for n in k["held_by_joint_limit"]}
    if results.get("objectives", {}).get("below_tol"):
        out["objective_near_tolerance"] = True
    c = results.get("contacts", {})
    sl = [n for n, e in c.get("contacts", {}).items()
          if e.get("max_cone") is not None and e["max_cone"] > CONE_TOL]
    if sl:
        out["contacts_at_friction_limit"] = sl
    out["summary"] = (f"{len(act)} active inequality constraint(s), {len(hits)} coordinate(s) "
                      f"at bounds, {len(k.get('saturated', []))} saturated actuator(s), "
                      f"{len(k.get('held_by_joint_limit', []))} joint(s) held by the passive limit")
    return out


REGISTRY["binding"] = binding
