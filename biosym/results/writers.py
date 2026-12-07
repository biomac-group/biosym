"""
File writers: text report, JSON summary, CSV time series, OpenSim motion
files, and the solution pickle -- plus the matching readers.

OpenSim
-------
write_mot() writes a standard OpenSim motion file (version 1, header ending in
`endheader`, tab-separated, a `time` column first). Rotational coordinates are
written in degrees with `inDegrees=yes`; translations stay in metres, which is
what OpenSim expects of an inDegrees file.

Column names must be OpenSim coordinate names. biosym prefixes its
coordinates with "q_" and, for multi-coordinate joints (a PlanarJoint, a
FreeJoint), names them <joint>_<coordinate> -- OpenSim's PlanarJoint
"pelvis_ground" has coordinates "rz", "tx", "ty", which biosym calls
"q_pelvis_ground_rz" etc. Given the .osim, every column is mapped to the real
coordinate name and its motion type is read from the file; without it the
"q_" is stripped and joint types decide the units.

The contact forces go to a separate `<stem>_grf.mot` with OpenSim's
ExternalForce column convention (<name>_force_vx/vy/vz, <name>_force_px/py/pz,
<name>_torque_x/y/z) and an ExternalLoads `<stem>_grf.xml` that applies each
force to its body. In the OpenSim GUI: File > Load Motion (the .mot), then
right-click the motion > Associate Motion Data (the _grf.mot) to see the force
arrows; the .xml is what Static Optimization / ID / CMC need.

Full cycle
----------
A half-cycle solution (periodicity with left/right symmetry) can be written as
a full cycle, `n_cycles` times over: the second half is the first with every
left/right pair swapped (and any `mirror_negate` coordinates sign-flipped,
needed for out-of-plane coordinates in 3D) and the forward translation shifted
by the distance travelled.
"""

from __future__ import annotations

import json
import os
import xml.sax.saxutils as _xml

import numpy as np

from .data import mirror_index, safe

# ======================================================================
# JSON
# ======================================================================
def jsonable(o):
    """Recursively convert numpy / bytes / non-finite floats for json.dump."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, bytes):
        return o.decode(errors="replace")
    if o is None or isinstance(o, (str, int, bool)):
        return o
    return str(o)


def summarize_settings(obj, max_items=12, depth=0):
    """Settings with large arrays and objects replaced by short descriptions,
    so the problem definition can go into the report and the JSON."""
    if depth > 8:
        return "..."
    if isinstance(obj, dict):
        return {str(k): summarize_settings(v, max_items, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if len(obj) > max_items and all(isinstance(x, (int, float)) for x in obj):
            return f"<{len(obj)} numbers>"
        return [summarize_settings(v, max_items, depth + 1) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    a = safe(lambda: np.asarray(obj))
    if a is not None and a.dtype != object:
        return a.tolist() if a.size <= max_items else f"<array {tuple(a.shape)}>"
    return f"<{type(obj).__name__}>"


def write_json(path, summary):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jsonable(summary), f, indent=2)
    return path


# ======================================================================
# time series
# ======================================================================
def timeseries(data, include=("q", "qd", "qdd", "controls", "forces", "passive",
                              "power", "contacts", "activations", "muscles", "raw", "bodies")):
    """Ordered {column: (n,) array} of every per-node quantity, SI units.

    Columns: time, node; q_* (rad / m); qd_*, qdd_*; u_<actuator> (controls,
    fraction of strength for torque actuators); a_<muscle>; force_<coord>
    (actuator generalized force, N.m / N); passive[_<term>]_<coord>;
    power_<coord> (force * qd, W); <contact>_F{x,y,z} and _p{x,y,z} (contact
    force N and application point m, ground frame); limb_<limb>_Fv (sum of a
    limb's vertical contact forces, N); muscle_force_/tendon_force_<muscle>
    (N); every other state field under its model name (tau, ext_forces,
    contact-model states); tracked body origins <body>_{x,y,z}. One row per
    node of the solved window (not mirrored: the window as solved).
    """
    cols = {"time": data.time, "node": np.arange(data.n, dtype=float)}
    cn = data.coord_names
    if "q" in include:
        cols.update({n: data.q[:, i] for i, n in enumerate(cn)})
    if "qd" in include and data.qd is not None:
        cols.update({"qd_" + n[2:] if n.startswith("q_") else "qd_" + n: data.qd[:, i]
                     for i, n in enumerate(cn)})
    if "qdd" in include and data.qdd is not None:
        cols.update({"qdd_" + n[2:] if n.startswith("q_") else "qdd_" + n: data.qdd[:, i]
                     for i, n in enumerate(cn)})
    if "controls" in include and data.controls is not None:
        cols.update({f"u_{n}": data.controls[:, j] for j, n in enumerate(data.actuator_names)})
    if "activations" in include and data.activations is not None:
        cols.update({f"a_{n}": data.activations[:, j]
                     for j, n in enumerate(data.activation_names)})
    if "forces" in include and data.gen_force is not None:
        cols.update({"force_" + _base(n): data.gen_force[:, i] for i, n in enumerate(cn)
                     if np.any(data.gen_force[:, i])})
    if "passive" in include and data.passive is not None:
        for term, arr in data.passive.items():
            tag = "passive" if term == "total" else f"passive_{term}"
            cols.update({f"{tag}_{_base(n)}": arr[:, i] for i, n in enumerate(cn)
                         if np.any(arr[:, i])})
    if "power" in include and data.gen_force is not None and data.qd is not None:
        P = data.gen_force * data.qd
        cols.update({"power_" + _base(n): P[:, i] for i, n in enumerate(cn) if np.any(P[:, i])})
    if "contacts" in include and data.contact_force is not None:
        ax = "xyz"
        for c, n in enumerate(data.contact_names):
            for a in range(3):
                cols[f"{n}_F{ax[a]}"] = data.contact_force[:, c, a]
            if data.contact_pos is not None:
                for a in range(3):
                    cols[f"{n}_p{ax[a]}"] = data.contact_pos[:, c, a]
    if "contacts" in include and data.contact_force is not None and getattr(data, "limbs", None):
        Fv = data.up_sign * data.contact_force[:, :, data.vertical_axis]
        for g in data.limbs:
            cols[f"limb_{g['name']}_Fv"] = Fv[:, g["contacts"]].sum(axis=1)
    if "raw" in include:
        for field, (names, X) in (getattr(data, "raw_states", None) or {}).items():
            for j, n in enumerate(names):
                key = n if n not in cols else f"{field}_{n}"
                cols[key] = X[:, j]
    if "muscles" in include and getattr(data, "muscle_force", None) is not None:
        mn = data.activation_names or [f"muscle_{i}" for i in range(data.muscle_force.shape[1])]
        for j, n in enumerate(mn[:data.muscle_force.shape[1]]):
            cols[f"muscle_force_{n}"] = data.muscle_force[:, j]
            if data.tendon_force is not None and j < data.tendon_force.shape[1]:
                cols[f"tendon_force_{n}"] = data.tendon_force[:, j]
    if "bodies" in include and data.body_pos:
        for b in data.track_bodies:
            for a in range(3):
                cols[f"{b}_{'xyz'[a]}"] = data.body_pos[b][:, a]
    return cols


def _base(n):
    return n[2:] if n.startswith("q_") else n


def write_csv(path, cols):
    names = list(cols)
    M = np.column_stack([np.asarray(cols[k], dtype=float) for k in names])
    np.savetxt(path, M, delimiter=",", header=",".join(names), comments="", fmt="%.10g")
    return path


# ======================================================================
# OpenSim
# ======================================================================
def read_osim_coordinates(osim_file):
    """[(joint, coordinate, motion_type)] from an .osim, in file order."""
    import re
    import xml.etree.ElementTree as ET
    with open(osim_file, encoding="utf-8", errors="replace") as f:
        text = f.read()
    # OpenSim writes tags such as <HuntCrossleyForce::ContactParameters>,
    # which strict XML parsers reject; make them legal before parsing.
    text = re.sub(r"<(/?)([\w.]+)::([\w.:]+)", lambda m: f"<{m[1]}{m[2]}__{m[3].replace(':', '_')}",
                  text)
    root = ET.fromstring(text.encode("utf-8"))
    out = []
    for joint in root.iter():
        if not joint.tag.endswith("Joint") or "name" not in joint.attrib:
            continue
        for coord in joint.iter("Coordinate"):
            mt = coord.findtext("motion_type")
            out.append((joint.attrib["name"], coord.attrib["name"],
                        (mt or "").strip().lower()))
    return out


def opensim_columns(data, osim_file=None):
    """[(opensim_name, coordinate_index, is_rotational)] and unmapped names."""
    osim = None
    if osim_file:
        try:
            osim = read_osim_coordinates(osim_file)
        except Exception as exc:
            data.warnings.append(f"could not read {osim_file} ({type(exc).__name__}: {exc}); "
                                 ".mot uses biosym names")
    cols, unmapped = [], []
    for i, n in enumerate(data.coord_names):
        base = _base(n)
        rot = data.coord_kind[i] == "rot"
        name = base
        if osim:
            hit = next((c for c in osim if c[1] == base), None) or \
                next((c for c in osim if f"{c[0]}_{c[1]}" == base), None)
            if hit is None:
                unmapped.append(n)
            else:
                name = hit[1]
                if hit[2]:
                    rot = hit[2] == "rotational"
        cols.append((name, i, rot))
    return cols, unmapped


def full_cycle(data, n_cycles=1, mirror_negate=()):
    """(time, Q, index_map) over n_cycles full cycles from a half-cycle window.

    The mirror swaps every left/right coordinate pair, negates the listed
    coordinates and shifts the forward translation by the travel per half.
    For a full-cycle window it simply repeats the window.
    """
    Q, t = data.q, data.time
    if data.is_static or not data.h:
        return t, Q
    neg = {data.coord_names.index(c if c.startswith("q_") else "q_" + c)
           for c in mirror_negate if (c if c.startswith("q_") else "q_" + c) in data.coord_names}
    perm = mirror_index(data.coord_names) if data.half_cycle else list(range(Q.shape[1]))
    return _repeat_window(data, Q, perm, neg, n_cycles)


def _repeat_window(data, X, perm, neg=(), n_cycles=1, shift_axis=None):
    """Chain copies of a per-node window into full cycles.

    X is (n, k) or (n, k, 3). Each copy is the previous one with `perm`
    applied to axis 1 on a half-cycle (left/right swap), `neg` columns
    negated, and the forward position advanced by the travel per window --
    column forward_index(data) of a coordinate array, or `shift_axis` of the
    last dimension for point arrays (False: no shift, for forces).

    If the grid has an implicit node N (data.extra_node: the window spans N
    intervals and node N is the copy of node 0), copies are stacked whole
    and the closing node is appended, so the motion ends exactly at
    n_windows * dur. Otherwise node N-1 already is that copy and each new
    copy drops its first node.
    """
    from .metrics import forward_index, travel
    halves = 2 * n_cycles if data.half_cycle else n_cycles
    step = travel(data) or 0.0
    i_fwd = forward_index(data) if shift_axis is None else None
    extra = bool(getattr(data, "extra_node", False))

    def advance(block):
        nxt = block[:, perm].copy() if data.half_cycle else block.copy()
        if data.half_cycle:
            for i in neg:
                nxt[:, i] = -nxt[:, i]
        if shift_axis is False:
            pass                          # forces/moments: no shift
        elif shift_axis is not None:
            nxt[..., shift_axis] += step
        elif i_fwd is not None:
            nxt[:, i_fwd] += step
        return nxt

    blocks, cur = [X], X
    for _ in range(halves - 1):
        cur = advance(cur)
        blocks.append(cur if extra else cur[1:])
    if extra:
        blocks.append(advance(cur)[:1])   # closing node at t = halves * dur
    Xf = np.concatenate(blocks)
    return np.arange(Xf.shape[0]) * data.h, Xf


def write_mot(path, time, columns, in_degrees=True, name=None):
    """Write an OpenSim .mot. `columns` is an ordered {label: (n,) array}."""
    labels = list(columns)
    M = np.column_stack([np.asarray(time, float)] + [np.asarray(columns[k], float) for k in labels])
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{name or os.path.splitext(os.path.basename(path))[0]}\n")
        f.write("version=1\n")
        f.write(f"nRows={M.shape[0]}\n")
        f.write(f"nColumns={M.shape[1]}\n")
        f.write(f"inDegrees={'yes' if in_degrees else 'no'}\n")
        f.write("endheader\n")
        f.write("\t".join(["time"] + labels) + "\n")
        for row in M:
            f.write("\t".join(f"{v:.8f}" for v in row) + "\n")
    return path


def read_mot(path):
    """{column: array} from an OpenSim .mot/.sto (header up to endheader)."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.strip().lower() == "endheader")
    labels = lines[k + 1].split("\t")
    M = np.loadtxt(lines[k + 2:], ndmin=2)
    return {lab: M[:, i] for i, lab in enumerate(labels)}


def write_coordinates_mot(path, data, osim_file=None, full=False, n_cycles=1,
                          mirror_negate=()):
    """Coordinates as an OpenSim motion. Returns (path, unmapped_names)."""
    cols, unmapped = opensim_columns(data, osim_file)
    if full and getattr(data, "periodic", False):
        # n_cycles whole strides: a half-stride window is mirrored into a
        # stride, then strides are chained, each shifted forward by the
        # distance travelled -- the same motion repeated, nothing re-solved.
        t, Q = full_cycle(data, n_cycles, mirror_negate)
    else:
        t, Q = data.time, data.q
    if data.is_static:
        # OpenSim needs two rows to show a motion; repeat the pose over 1 s.
        t, Q = np.array([0.0, 1.0]), np.vstack([Q[0], Q[0]])
    out = {name: (np.degrees(Q[:, i]) if rot else Q[:, i]) for name, i, rot in cols}
    write_mot(path, t, out, in_degrees=True)
    return path, unmapped


def write_grf(stem, data, full=False, n_cycles=1, mirror_negate=()):
    """Contact forces as <stem>_grf.mot plus an ExternalLoads <stem>_grf.xml.

    Geometry-level contacts: force at the contact application point, no
    torque. Body-level contacts: force at the body origin plus the moment.
    """
    F = data.contact_force
    P = data.contact_pos
    M = data.contact_moment
    names = list(data.contact_names)
    t = data.time
    if full and getattr(data, "periodic", False) and not data.is_static and data.h:
        perm = mirror_index(names) if data.half_cycle else list(range(len(names)))
        # Forces and moments are not shifted; points move with the travel.
        t, F = _repeat_window(data, F, perm, n_cycles=n_cycles, shift_axis=False)
        _, P = _repeat_window(data, P, perm, n_cycles=n_cycles,
                              shift_axis=data.horizontal_axes[0])
        if M is not None:
            _, M = _repeat_window(data, M, perm, n_cycles=n_cycles, shift_axis=False)
    if data.is_static:
        t = np.array([0.0, 1.0])
        F, P = np.repeat(F[:1], 2, 0), np.repeat(P[:1], 2, 0)
        M = None if M is None else np.repeat(M[:1], 2, 0)
    cols = {}
    for c, n in enumerate(names):
        for a, ax in enumerate("xyz"):
            cols[f"{n}_force_v{ax}"] = F[:, c, a]
        for a, ax in enumerate("xyz"):
            cols[f"{n}_force_p{ax}"] = P[:, c, a]
        for a, ax in enumerate("xyz"):
            cols[f"{n}_torque_{ax}"] = M[:, c, a] if M is not None else np.zeros(F.shape[0])
    mot = write_mot(f"{stem}_grf.mot", t, cols, in_degrees=False)
    xml_path = f"{stem}_grf.xml"
    with open(xml_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8" ?>\n<OpenSimDocument Version="40000">\n')
        f.write('  <ExternalLoads name="externalloads">\n    <objects>\n')
        for c, n in enumerate(names):
            body = data.contact_bodies[c]
            f.write(f'      <ExternalForce name="{_xml.escape(n)}">\n'
                    f'        <applied_to_body>{_xml.escape(body)}</applied_to_body>\n'
                    f'        <force_expressed_in_body>ground</force_expressed_in_body>\n'
                    f'        <point_expressed_in_body>ground</point_expressed_in_body>\n'
                    f'        <force_identifier>{_xml.escape(n)}_force_v</force_identifier>\n'
                    f'        <point_identifier>{_xml.escape(n)}_force_p</point_identifier>\n'
                    f'        <torque_identifier>{_xml.escape(n)}_torque_</torque_identifier>\n'
                    f'        <data_source_name>Unassigned</data_source_name>\n'
                    f'      </ExternalForce>\n')
        f.write('    </objects>\n    <groups />\n')
        f.write(f'    <datafile>{_xml.escape(os.path.basename(mot))}</datafile>\n')
        f.write('  </ExternalLoads>\n</OpenSimDocument>\n')
    return mot, xml_path


# ======================================================================
# pickle
# ======================================================================
def write_pickle(path, solution, settings, summary):
    """Everything needed to reload or re-report without re-solving."""
    import cloudpickle
    states = getattr(solution, "states", None)
    globals_ = getattr(solution, "globals", None)
    if states is None and isinstance(solution, tuple):
        states, globals_ = solution
    blob = dict(solution=(states, globals_), info=getattr(solution, "info", None),
                objective_values=getattr(solution, "objective_values", None),
                constraint_values=getattr(solution, "constraint_values", None),
                settings=settings, summary=summary, format="biosym.results/1")
    with open(path, "wb") as f:
        cloudpickle.dump(blob, f)
    return path


def load_results(path):
    """Read saved results back.

    Accepts the `<stem>_solution.pkl` written by save_results, the
    ((states, globals), info, settings) tuple Collocation.solve() writes, a
    `<stem>_summary.json`, or just the stem. Returns a dict with whatever is
    available: solution, info, settings, summary.
    """
    p = str(path)
    cands = [p, p + "_solution.pkl", p + "_summary.json"]
    p = next((c for c in cands if os.path.isfile(c)), None)
    if p is None:
        raise FileNotFoundError(f"no results at {path}")
    if p.endswith(".json"):
        with open(p, encoding="utf-8") as f:
            return dict(summary=json.load(f))
    import cloudpickle
    with open(p, "rb") as f:
        blob = cloudpickle.load(f)
    if isinstance(blob, dict) and "solution" in blob:
        return blob
    (x, info, settings) = blob                      # Collocation.solve format
    sol = x if isinstance(x, tuple) and len(x) == 2 else (x, None)
    return dict(solution=sol, info=info, settings=settings, summary=None)


# ======================================================================
# text report
# ======================================================================
class _Text:
    def __init__(self):
        self.lines = []

    def __call__(self, s=""):
        self.lines.append(str(s))

    def h(self, title):
        self.lines += ["", "-" * 78, title.upper(), "-" * 78]

    @property
    def text(self):
        return "\n".join(self.lines) + "\n"


def _f(v, fmt="{:.4g}"):
    if v is None:
        return "-"
    if isinstance(v, (float, np.floating)):
        return fmt.format(v) if np.isfinite(v) else "nan"
    return str(v)


def window_kind(data):
    if data.is_static:
        return "static"
    if not data.periodic:
        return "not periodic (as solved)"
    return ("half stride (periodicity with left/right symmetry); full stride = window + mirror"
            if data.half_cycle else "full stride (periodic)")


def report_text(data, metrics, problem, files=None):
    """The comprehensive text report."""
    t = _Text()
    t("=" * 78)
    t(f"BIOSYM OPTIMIZATION REPORT{('  -  ' + data.title) if data.title else ''}")
    t("=" * 78)
    t(f"generated     {data.created}")
    if data.model_name:
        t(f"model         {data.model_name}")
    if data.osim_file:
        t(f"osim          {data.osim_file}")
    kind = "static (single node)" if data.is_static else f"trajectory ({data.n} nodes)"
    t(f"problem       {kind}")
    if not data.is_static:
        t(f"window        {window_kind(data)}")

    s = metrics.get("solver", {})
    t.h("solver")
    t(f"status        {s.get('status')}  ({'converged' if s.get('converged') else 'NOT CONVERGED'})")
    t(f"message       {s.get('status_msg')}")
    for k in ("iter_count", "obj_val", "wall_time_setup", "wall_time_solve", "wall_time_total",
              "last_logged_iteration", "final_inf_pr", "final_inf_du", "final_mu",
              "overall_nlp_error"):
        if k in s:
            t(f"{k:<24}{_f(s[k])}")
    t(f"variables     {s.get('n_variables')}    constraint rows  {s.get('n_constraints')}")

    b = metrics.get("binding")
    if b:
        t.h("limits reached (what shapes this solution)")
        t(f"  {b.get('summary', '')}")
        for n, a in (b.get("active_inequality_constraints") or {}).items():
            t(f"  active constraint      {n:<26} {a['n_active']}/{a['rows']} rows")
        for n, side in (b.get("coordinates_at_bounds") or {}).items():
            t(f"  at {side + ' bound':<19} {n}")
        for n in b.get("saturated_actuators") or []:
            t(f"  saturated actuator     {n}")
        for n, share in (b.get("held_by_joint_limit") or {}).items():
            t(f"  held by joint limit    {n:<26} passive limit moment = {100*share:.0f} % of active")
        for n in b.get("contacts_at_friction_limit") or []:
            t(f"  at friction limit      {n}")
        if b.get("objective_near_tolerance"):
            t("  objective within 100x of tol")

    # ---------------------------------------------------- problem definition
    t.h("problem definition")
    for k, v in (problem.get("solver_settings") or {}).items():
        if k in ("output",):
            continue
        t(f"  {k:<26}{json.dumps(jsonable(v))}")
    if problem.get("bounds"):
        t("  bounds:")
        for k, v in problem["bounds"].items():
            t(f"    {k:<24}{json.dumps(jsonable(v))}")
    if problem.get("initial_guess"):
        t(f"  initial guess             {json.dumps(jsonable(problem['initial_guess']))}")

    if "objectives" in metrics:
        o = metrics["objectives"]
        t.h("objectives")
        t(f"  {'term':<28}{'weight':>10}{'raw':>14}{'weighted':>14}{'share':>9}")
        for name, r in o["terms"].items():
            sh = "-" if r["share"] is None else f"{100*r['share']:.1f}%"
            t(f"  {name:<28}{_f(r['weight']):>10}{_f(r['raw'], '{:.4e}'):>14}"
              f"{_f(r['weighted'], '{:.4e}'):>14}{sh:>9}")
        t(f"  {'TOTAL':<28}{'':>10}{'':>14}{o['total']:>14.4e}")
        args = {r["name"]: r["args"] for r in data.objectives if r.get("args")}
        if args:
            t("  arguments:")
            for n, a in args.items():
                t(f"    {n}: {json.dumps(jsonable(a))}")

    if "constraints" in metrics:
        c = metrics["constraints"]
        t.h("constraints")
        t(f"  {'term':<26}{'weight':>8}{'bounds':>18}{'rows':>7}{'max viol':>11}{'max |g|':>11}"
          f"{'min margin':>12}{'active':>8}")
        for name, r in c["terms"].items():
            mm = _f(r.get("min_margin"), "{:.3e}")
            act = r.get("n_active", "-")
            flag = "  <-- VIOLATED" if r["max_violation"] > 1e-6 else ""
            t(f"  {name:<26}{_f(r.get('weight')):>8}{r['bounds']:>18}{r['rows']:>7}"
              f"{r['max_violation']:>11.2e}{r['max_abs']:>11.2e}{mm:>12}{act!s:>8}{flag}")
            if r.get("active_rows"):
                t(f"      active rows: {r['active_rows'][:20]}"
                  + (" ..." if len(r["active_rows"]) > 20 else ""))
            if r.get("describe"):
                for ln in str(r["describe"]).splitlines():
                    t(f"      {ln.strip()}")
            if r.get("args"):
                t(f"      args: {json.dumps(jsonable(r['args']))}")
        t(f"  worst violation {c['max_violation']:.2e}")

    if "timing" in metrics:
        m = metrics["timing"]
        t.h("timing and speed")
        for k in ("nodes", "duration_s", "node_interval_s", "prescribed_speed", "travel_m",
                  "displacement_speed", "mean_forward_velocity", "speed_mismatch_pct", "half_cycle", "periodic",
                  "cycle_duration_s", "cycle_length_m", "cycle_frequency_hz"):
            if k in m:
                t(f"  {k:<24}{_f(m[k])}")

    if "kinematics" in metrics:
        m = metrics["kinematics"]
        t.h("kinematics" + (f" ({m['over']})" if m.get("over") else ""))
        hdr = "value" if data.is_static else "min        max      range"
        t(f"  {'coordinate':<28}{'unit':>5}   {hdr}" + ("" if data.is_static else "   peak speed") +
          "   bound margin")
        for n, c in m["coordinates"].items():
            bm = c.get("bound_margin_frac")
            bm_s = "-" if bm is None else f"{100*bm:.1f}% of range"
            if c.get("at_bound"):
                bm_s += f"  <-- at {c['at_bound']} bound"
            if data.is_static:
                t(f"  {n:<28}{c['unit']:>5}   {c['min']:>9.3f}   {bm_s}")
            else:
                t(f"  {n:<28}{c['unit']:>5}   {c['min']:>9.3f}{c['max']:>10.3f}{c['range']:>10.3f}"
                  f"   {_f(c.get('peak_speed')):>9}   {bm_s}")
        if m["at_position_bound"]:
            t(f"  at position bound: {', '.join(m['at_position_bound'])}")
        if m["at_velocity_bound"]:
            t(f"  at velocity bound: {', '.join(m['at_velocity_bound'])}")

    if "symmetry" in metrics:
        m = metrics["symmetry"]
        t.h("left / right")
        if m.get("note"):
            t(f"  {m['note']}")
        for n, p in m["pairs"].items():
            if data.is_static:
                t(f"  {n:<24}R {p['right']:>9.3f}  L {p['left']:>9.3f}  diff {p['diff']:>8.3f} {p['unit']}")
            elif "rom" in p:
                t(f"  {n:<24}ROM {p['rom']:>9.3f} {p['unit']:<4} phase shift R-L "
                  f"{_f(p.get('phase_shift_pct'), '{:.0f}')} %")
            else:
                t(f"  {n:<24}ROM R {p['rom_right']:>9.3f}  L {p['rom_left']:>9.3f}  "
                  f"diff {p['rom_diff']:>8.3f} {p['unit']}  phase shift "
                  f"{_f(p.get('phase_shift_pct'), '{:.0f}')} %")

    if "kinetics" in metrics:
        m = metrics["kinetics"]
        t.h("actuators")
        t(f"  {'actuator':<28}{'strength':>11}{'peak force':>12}{'peak |u|':>10}{'rms |u|':>10}{'of bound':>10}")
        for n, a in m["actuators"].items():
            fb = a.get("peak_fraction_of_bound")
            t(f"  {n:<28}{_f(a.get('strength')):>11}{_f(a.get('peak_force')):>12}"
              f"{a['peak_control']:>10.4f}{a['rms_control']:>10.4f}"
              f"{('-' if fb is None else f'{100*fb:.0f}%'):>10}")
        if m.get("saturated"):
            t(f"  saturated: {', '.join(m['saturated'])}")
        if m.get("passive"):
            t("  passive generalized forces (peak over nodes)")
            terms = sorted({k for e in m["passive"].values() for k in e if k.startswith("peak_")
                            and k != "peak_active"})
            t(f"    {'coordinate':<26}{'passive':>11}{'active':>11}"
              + "".join(f"{x[5:]:>11}" for x in terms) + f"{'limit/act':>11}")
            for n, e in m["passive"].items():
                ls = e.get("limit_share")
                t(f"    {n:<26}{e['peak']:>11.3e}{_f(e.get('peak_active'), '{:.3e}'):>11}"
                  + "".join(f"{e.get(x, 0.0):>11.3e}" for x in terms)
                  + f"{('-' if ls is None else f'{100*ls:.0f}%'):>11}")
            if m.get("held_by_joint_limit"):
                t(f"  held by the passive joint limit (limit moment > 30 % of active): "
                  f"{', '.join(m['held_by_joint_limit'])}")

    if "energetics" in metrics:
        m = metrics["energetics"]
        t.h("mechanical work (actuators)")
        for k in ("positive_work_J", "negative_work_J", "absolute_work_J", "net_work_J",
                  "positive_work_per_cycle_J", "absolute_work_per_cycle_J",
                  "mean_positive_power_W", "passive_net_work_J",
                  "cost_of_transport_positive", "cost_of_transport_absolute"):
            if k in m:
                t(f"  {k:<30}{_f(m[k])}")
        per = m.get("positive_work_by_coordinate_per_cycle_J") or {}
        if per:
            t("  positive work per coordinate, full cycle (J):")
            for n, v in sorted(per.items(), key=lambda kv: -kv[1]):
                t(f"    {n:<28}{v:.3e}")
        t("  (backward-Euler sum over the window, as in the dynamics; cost of transport "
          "= W / (m g d), mechanical, not metabolic)")

    if "contacts" in metrics:
        m = metrics["contacts"]
        t.h(f"contacts ({m['level']} level, {m['model']})")
        t(f"  {'contact':<24}{'body':<16}{'duty':>6}{'peak%BW':>9}{'mean%BW':>9}"
          f"{'cone':>7}{'slip m/s':>10}{'touchdown':>10}")
        for n, e in m["contacts"].items():
            t(f"  {n:<24}{e['body'][:15]:<16}{e['duty']:>6.2f}{e['peak_pct_bw']:>9.1f}"
              f"{e['mean_pct_bw']:>9.1f}{_f(e.get('max_cone'), '{:.3f}'):>7}"
              f"{_f(e.get('max_slip_speed'), '{:.4f}'):>10}{_f(e.get('touchdown_node')):>10}")
        t(f"  total vertical support: min {m['support_min_pct_bw']:.1f} % BW, "
          f"max {m['support_max_pct_bw']:.1f} % BW; contacts down {m['contacts_down_min']}"
          f"..{m['contacts_down_max']}")
        if m.get("load_by_limb_pct_bw"):
            t("  mean load per limb: " + ", ".join(f"{k} {v:.1f} % BW"
                                                   for k, v in m["load_by_limb_pct_bw"].items()))
        if "mean_vertical_force_pct_bw" in m:
            t(f"  impulse over the window: vertical {m['mean_vertical_force_pct_bw']:.1f} % BW "
              f"(periodic: 100), horizontal "
              f"{', '.join(f'{v:.2f}' for v in np.atleast_1d(m['mean_horizontal_force_pct_bw']))}"
              " % BW (0)")
        if "vertical_force_pct_bw" in m:
            t(f"  static balance: vertical {m['vertical_force_pct_bw']:.1f} % BW (100)")
        if not data.is_static:
            nf = len(next(iter(m["footfall"].values()), ""))
            span = (f"full cycle, nodes 0 -> {nf-1} (second half = mirrored window)"
                    if data.half_cycle else f"node 0 -> {nf-1}")
            t(f"  footfall ('#' = loaded > {100*data.load_frac:.0f} % BW), {span}")
            for n, bar in m["footfall"].items():
                t(f"    {n:<24}{bar}")

    if "gait" in metrics:
        g = metrics["gait"]
        t.h("gait descriptors")
        for k, v in g.items():
            if k in ("limbs", "limb_phase_by_side", "footfall_sequence"):
                continue
            t(f"  {k:<26}{_f(v)}")
        if g.get("footfall_sequence"):
            t(f"  footfall sequence         {' -> '.join(g['footfall_sequence'])}")
        if g.get("limbs"):
            t(f"  {'limb':<16}{'side':>5}{'duty':>7}{'touchdown %':>13}{'liftoff %':>11}"
              f"{'stances':>9}  contacts")
            for n, e in g["limbs"].items():
                t(f"  {n:<16}{str(e['side'] or '-'):>5}{e['duty']:>7.2f}"
                  f"{_f(e['touchdown_pct'], '{:.1f}'):>13}{_f(e['liftoff_pct'], '{:.1f}'):>11}"
                  f"{e['stance_periods']:>9}  {', '.join(e['contacts'])}")
        for side, e in (g.get("limb_phase_by_side") or {}).items():
            t(f"  limb phase {side}: {e['limb_phase']:.3f} (fore {e['fore']} after hind {e['hind']})")

    if "bodies" in metrics:
        t.h("tracked bodies (origin position, m)")
        for b, e in metrics["bodies"].items():
            for ax in ("x", "y", "z"):
                if ax in e:
                    v = e[ax]
                    tag = " (vertical)" if ax == e["vertical_axis"] else ""
                    t(f"  {b:<20}{ax}{tag:<12} min {v['min']:.4f}  max {v['max']:.4f}  "
                      f"mean {v['mean']:.4f}  range {v['range']:.4f}")

    if "muscles" in metrics:
        m = metrics["muscles"]
        t.h("muscle activations")
        for n, e in m["activations"].items():
            t(f"  {n:<28} peak {e['peak']:.3f}  mean {e['mean']:.3f}")

    if "tracking" in metrics:
        m = metrics["tracking"]
        t.h("tracking (simulation vs experiment)")
        for src in m.get("sources", []):
            t(f"  source  {src}")
        for grp in ("coordinates", "grf"):
            if m.get(grp):
                t(f"  {'':<22}{'unit':>6}{'RMSE':>10}{'MAE':>10}{'max':>10}{'R2':>8}{'r':>8}")
                for n, e in m[grp].items():
                    t(f"  {n:<22}{str(e['unit']):>6}{e['rmse']:>10.3g}{e['mae']:>10.3g}"
                      f"{e['max_error']:>10.3g}{_f(e['r2'], '{:.3f}'):>8}{_f(e['corr'], '{:.3f}'):>8}")
        for k in ("mean_angle_rmse_deg", "mean_grf_rmse_pct_bw"):
            if k in m:
                t(f"  {k:<26}{_f(m[k])}")

    if "constants" in metrics:
        t.h("tunable constants")
        t(f"  {'name':<34}{'initial':>14}{'final':>14}{'change %':>10}")
        for n, e in metrics["constants"]["values"].items():
            t(f"  {n:<34}{e['initial']:>14.6g}{e['final']:>14.6g}{_f(e['change_pct'], '{:.2f}'):>10}")

    known = {"solver", "objectives", "constraints", "binding", "timing", "kinematics", "symmetry",
             "kinetics", "energetics", "contacts", "gait", "bodies", "muscles", "tracking",
             "constants"}
    for g, m in metrics.items():
        if g in known:
            continue
        t.h(g)
        for k, v in (m or {}).items():
            t(f"  {k:<30}{json.dumps(jsonable(v))}")

    from .metrics import DEFINITIONS
    t.h("how the numbers are computed")
    for k, v in DEFINITIONS.items():
        if k in metrics or k == "general":
            t(f"  {k}:")
            for ln in v.strip().splitlines():
                t(f"    {ln.strip()}")

    t.h("warnings")
    if data.warnings:
        for w in data.warnings:
            t(f"  - {w}")
    else:
        t("  none")

    if files:
        t.h("files")
        for k, v in files.items():
            for p in (v if isinstance(v, (list, tuple)) else [v]):
                t(f"  {k:<12}{p}")
    t("=" * 78)
    return t.text


def brief_text(data, metrics, files=None):
    """A few lines for the terminal."""
    s = metrics.get("solver", {})
    o = metrics.get("objectives", {})
    c = metrics.get("constraints", {})
    lines = [f"{'converged' if s.get('converged') else 'NOT CONVERGED'} "
             f"(status {s.get('status')})"
             + (f", {s['iter_count']} iterations" if "iter_count" in s else "")
             + (f", {s['wall_time_total']:.0f} s" if "wall_time_total" in s else ""),
             f"objective {o.get('total', float('nan')):.4e}"
             + "  [" + ", ".join(f"{n} {100*(r['share'] or 0):.0f}%"
                                for n, r in o.get("terms", {}).items()) + "]",
             f"worst constraint violation {c.get('max_violation', float('nan')):.2e}"]
    for w in data.warnings:
        lines.append(f"  ! {w}")
    if files:
        for k, v in files.items():
            for p in (v if isinstance(v, (list, tuple)) else [v]):
                lines.append(f"  wrote {p}")
    return "\n".join(lines)
