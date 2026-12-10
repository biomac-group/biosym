"""
Extract everything a report needs from a solved collocation problem, once.

`collect(ocp, solution)` returns a ResultData: plain numpy arrays and lists,
no JAX, no biosym objects needed afterwards. Metrics, the text report, the
OpenSim files and the plots all read from this one object, so each quantity is
computed in exactly one place.

Nothing here is specific to a species, a number of legs or a 2D/3D model:
  * vertical = the axis gravity acts along; "horizontal" = the other axes.
  * rotational vs translational coordinates come from the joint types (hinge /
    slide), falling back to the OpenSim-style _tx/_ty/_tz suffixes.
  * left/right pairs are inferred from the names (_r/_l, _right/_left, ...).
  * contact forces come from the model's own contact model -- per contact
    geometry when the law exposes force_fn (Hunt-Crossley, spring-damper),
    otherwise per body from its forward().

Every optional piece is guarded: a missing attribute on one toolbox build
costs that piece of the report, never the whole report.
"""

from __future__ import annotations

import time as _time
from types import SimpleNamespace

import numpy as np

#: Suffixes of translational coordinates, used when joint types are unknown.
TRANSLATION_SUFFIXES = ("_tx", "_ty", "_tz")

#: (right, left) tokens tried in order when pairing names across the midline.
#: Infix forms first, so "_r_" is not read as "_r" plus junk.
SIDE_TOKENS = (
    ("_right_", "_left_"), ("_right", "_left"),
    ("_r_", "_l_"), ("_r", "_l"),
    ("_R_", "_L_"), ("_R", "_L"),
)


# ======================================================================
# small helpers
# ======================================================================
def safe(fn, default=None):
    """fn(), or `default` if it raises."""
    try:
        return fn()
    except Exception:
        return default


def as_2d(v, n=None):
    """(n_nodes, k) float array from a single-node or batched field."""
    if v is None:
        return None
    v = np.asarray(v, dtype=float)
    if v.ndim == 0:
        v = v.reshape(1, 1)
    elif v.ndim == 1:
        v = v[None, :]
    return v[:n] if n is not None else v


def unique_names(names):
    """Disambiguate repeats with #2, #3 (a term listed twice in a setup)."""
    seen, out = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}#{seen[n]}")
    return out


def side_key(name):
    """(canonical_base, 'r'|'l') for a lateralised name, else None.

    hip_r_rz -> ("hip@_rz", "r"); hip_l_rz -> ("hip@_rz", "l").
    """
    for right, left in SIDE_TOKENS:
        for tok, side in ((right, "r"), (left, "l")):
            if tok.endswith("_"):
                if tok in name:
                    return name.replace(tok, "@_", 1), side
            elif name.endswith(tok):
                return name[: -len(tok)] + "@", side
    return None


def lr_pairs(names):
    """[(display, i_right, i_left)] for every name that has a partner."""
    buckets = {}
    for i, n in enumerate(names):
        k = side_key(n)
        if k is not None:
            buckets.setdefault(k[0], {})[k[1]] = i
    out = []
    for base, s in buckets.items():
        if "r" in s and "l" in s:
            disp = base.replace("@", "").replace("__", "_").strip("_")
            if disp.startswith("q_"):
                disp = disp[2:]
            out.append((disp, s["r"], s["l"]))
    out.sort(key=lambda p: p[1])
    return out


def mirror_index(names):
    """Index permutation swapping every left/right pair (identity otherwise)."""
    idx = list(range(len(names)))
    for _, ir, il in lr_pairs(names):
        idx[ir], idx[il] = il, ir
    return idx


# ======================================================================
# the container
# ======================================================================
class ResultData(SimpleNamespace):
    """Plain container for one solution. Arrays are (n_nodes, ...)."""

    def has(self, field):
        return getattr(self, field, None) is not None


# ======================================================================
# collection
# ======================================================================
def collect(ocp, solution, title=None, track_bodies=None, osim_file=None,
            load_frac=0.05, half_cycle=None, limbs=None, stick=True):
    """Read a solved problem into a ResultData.

    Parameters
    ----------
    ocp : Collocation
        The solved problem (model, settings, objective and constraint
        managers, variable bounds).
    solution : the namedtuple from ocp.solve(), or (states, globals)
    title : str, optional
    track_bodies : list of str, optional
        Bodies whose origin trajectories are reported (e.g. pelvis, a foot).
    osim_file : str, optional
        Only remembered here; used by the OpenSim writer for names and units.
    load_frac : float
        A contact counts as loaded above this fraction of body weight (default 5 %).
    half_cycle : bool, optional
        Window is half a cycle (periodicity with left/right symmetry).
        Inferred from the periodicity constraint when omitted.
    limbs : dict, optional
        {limb_name: [contact names]}. Default: inferred from the body tree
        (contacts whose bodies meet below a lateralised body form one limb).
    stick : bool
        Evaluate the stick figure (body and site positions) per node for the
        "stick" plot. Costs one forward-kinematics call per node.
    """
    model = ocp.model
    settings = getattr(ocp, "settings", {}) or {}
    states, globals_ = _split_solution(solution)
    d = ResultData(title=title, warnings=[], created=_time.strftime("%Y-%m-%d %H:%M:%S"),
                   osim_file=osim_file or _guess_osim(model), load_frac=float(load_frac))

    # ------------------------------------------------------------ solver
    info = dict(getattr(solution, "info", None) or {})
    msg = info.get("status_msg", b"")
    d.status = info.get("status")
    d.status_msg = msg.decode(errors="replace") if isinstance(msg, bytes) else str(msg)
    d.converged = d.status in (0, 1)
    d.solver = {k: _scalar(info[k]) for k in ("iter_count", "obj_val", "wall_time_setup",
                                               "wall_time_solve", "wall_time_total")
                if k in info and _scalar(info[k]) is not None}
    d.settings = settings
    d.solver_settings = dict(settings.get("settings", {}) or {})
    d.n_variables = safe(lambda: len(ocp.x0))
    d.n_constraints = safe(lambda: int(ocp.constraints.ncon))

    # ------------------------------------------------------------ grid
    d.nnodes = int(settings.get("nnodes", 1))
    d.nnodes_dur = int(settings.get("nnodes_dur", d.nnodes))
    d.is_static = d.nnodes == 1
    d.dur = _scalar(getattr(globals_, "dur", None)) if globals_ is not None else None
    d.speed = _scalar(getattr(globals_, "speed", None)) if globals_ is not None else None

    # ------------------------------------------------------------ model
    d.model_name = safe(lambda: str(getattr(model, "name", None) or model.dicts.get("name")))
    d.coord_names = list(model.coordinates.names)
    d.coord_kind = _coordinate_kinds(model, d.coord_names)
    g_vec = np.asarray(model.default_constants.g, dtype=float).ravel()[:3]
    d.gravity = float(np.abs(g_vec).max())
    d.vertical_axis = int(np.argmax(np.abs(g_vec)))
    d.up_sign = -float(np.sign(g_vec[d.vertical_axis]) or -1.0)
    d.horizontal_axes = [a for a in range(3) if a != d.vertical_axis]
    d.mass = float(np.sum(np.asarray(model.default_constants.mass)))
    d.weight = d.mass * d.gravity

    # ------------------------------------------------------------ kinematics
    Q = as_2d(states.q)
    d.n = min(d.nnodes, Q.shape[0])
    d.q = Q[:d.n]
    d.qd = as_2d(getattr(states, "qd", None), d.n)
    qdd = as_2d(getattr(states, "qdd", None), d.n)
    d.h = None
    d.extra_node = False
    if not d.is_static and d.dur and d.dur > 0:
        # biosym's grid: h = dur / (nnodes_dur - 1). For periodic problems
        # nnodes_dur = nnodes + 1: node N is not stored -- it is the periodic
        # (or mirrored) copy of node 0, at t = dur. If nnodes_dur is not in
        # the settings, the backward-Euler step the dynamics actually used
        # decides between dur/(N-1) and dur/N.
        d.h = d.dur / max(d.nnodes_dur - 1, 1)
        h_dyn = _dynamics_step(d.q, d.qd)
        if "nnodes_dur" not in settings and h_dyn is not None and d.n > 1:
            d.h = min((d.dur / (d.n - 1), d.dur / d.n), key=lambda v: abs(v - h_dyn))
        d.extra_node = d.h * (d.n - 1) < d.dur * (1 - 1e-9)
        d.time = np.arange(d.n) * d.h
        if qdd is None and d.qd is not None and d.n > 1:
            # Backward differences: the acceleration the dynamics used.
            qdd = np.vstack([np.full((1, d.qd.shape[1]), np.nan),
                             np.diff(d.qd, axis=0) / d.h])
    else:
        d.time = np.zeros(d.n)
    d.qdd = qdd
    d.half_cycle = _detect_half_cycle(ocp) if half_cycle is None else bool(half_cycle)
    d.periodic = _has_periodicity(ocp)

    # Full model states, per node, for FK / contact / passive evaluation.
    s_full = safe(lambda: _fill_states(model, states))
    d._s_full = s_full
    c_flat = safe(lambda: np.asarray(model.default_constants.filter("model").flatten()))

    # ------------------------------------------------------------ actuators
    _collect_actuators(d, model, states, s_full)

    # ------------------------------------------------------------ passive
    d.passive = _collect_passive(model, s_full, d.n, len(d.coord_names))

    # ------------------------------------------------------------ contacts
    _collect_contacts(d, model, s_full, c_flat)

    # ------------------------------------------------------------ bodies
    d.body_names = safe(lambda: [b if isinstance(b, str) else getattr(b, "name", str(b))
                                 for b in model.rigid_bodies], [])
    want = list(track_bodies or [])
    if d.contact_level == "body":
        want += [b for b in d.contact_bodies if b not in want]
    d.body_pos = None
    if want and s_full is not None:
        d.body_pos = _body_positions(model, s_full, d.n, d.body_names, want)
        if d.contact_level == "body" and d.body_pos:
            # Body-level contacts act at the body origin (plus a moment).
            d.contact_pos = np.stack([d.body_pos[b] for b in d.contact_bodies], axis=1)
    d.track_bodies = [b for b in (track_bodies or []) if d.body_pos and b in d.body_pos]
    d.body_parent = safe(lambda: _body_parents(model), {}) or {}
    d.limbs = limb_groups(d, limbs)
    d.ext_forces = as_2d(getattr(states, "ext_forces", None), d.n)
    # Every other state field the optimizer carries (joint moments as states,
    # external forces, contact-model states, ...), named where the model
    # names them -- so nothing in the solution is out of reach of the
    # time-series file.
    d.raw_states = _raw_states(model, states, d.n)
    # Hill-type muscles: fiber (contractile) and tendon forces, N.
    d.muscle_force = d.tendon_force = None
    _collect_muscle_forces(d, model, states)

    # ------------------------------------------------------------ stick figure
    d.vis = d.vis_full = None
    if stick:
        d.vis = safe(lambda: _vis_points(model, d.q))
        if d.vis is not None and d.half_cycle and not d.is_static and d.h:
            from .writers import full_cycle
            d.vis_full = safe(lambda: dict(d.vis, points=_vis_points(
                model, full_cycle(d)[1])["points"]))

    # ------------------------------------------------------------ bounds
    _collect_bounds(d, ocp, model)

    # ------------------------------------------------------------ cost / constraints
    d.objectives = _objective_rows(ocp, solution, states, globals_)
    d.constraints = _constraint_rows(ocp, solution, states, globals_)
    return d


# ======================================================================
# full-cycle view and limbs
# ======================================================================
def cycle_rows(data, X, names=None):
    """Per-node rows over the full cycle, for statistics.

    On a half-cycle window the second half is the window with every
    left/right pair of `names` swapped (axis 1 of X), so a right-side column
    then holds what its left partner did. Otherwise X itself. No forward
    shift: use writers.full_cycle for positions.
    """
    if X is None or not getattr(data, "half_cycle", False) or data.is_static:
        return X
    perm = mirror_index(list(names)) if names is not None else list(range(X.shape[1]))
    return np.concatenate([X, X[:, perm]])


def _body_parents(model):
    """{body: parent} from model.topology_tree (nodes: name, children)."""
    parent = {}

    def walk(nodes, up):
        for node in nodes or []:
            name = node.get("name") if isinstance(node, dict) else getattr(node, "name", None)
            kids = node.get("children") if isinstance(node, dict) else getattr(node, "children", [])
            if name is None:
                continue
            if up is not None:
                parent[name] = up
            walk(kids, name)

    walk(model.topology_tree, None)
    return parent


def _chain(body, parent):
    out = [body]
    while out[-1] in parent:
        out.append(parent[out[-1]])
    return out                     # body -> ... -> root


def limb_groups(d, override=None):
    """[dict(name, contacts=[idx], side, depth)] -- contacts grouped by limb.

    Two contacts belong to the same limb when their bodies meet at a
    lateralised body (femur_r, tarsus_r, ...); a limb is identified by its
    topmost lateralised body (root_body). depth = number of bodies between
    that body and the root (smaller = attached closer to the root body).
    Names: hind_r/hind_l/fore_r/fore_l for a quadruped (hind = the pair
    attached closer to the root body -- check this if your model's root is
    not the pelvis, or pass limbs=), leg_r/leg_l for a biped, else the root
    body's name. Falls back to one group per contact body.
    """
    names = list(getattr(d, "contact_names", []) or [])
    bodies = list(getattr(d, "contact_bodies", []) or [])
    if not names:
        return []
    if override:
        out = []
        for lname, members in override.items():
            idx = [names.index(m) for m in members if m in names]
            if idx:
                sk = side_key(lname)
                out.append(dict(name=str(lname), contacts=idx, side=sk[1] if sk else None,
                                depth=None))
        return out
    parent = getattr(d, "body_parent", {}) or {}
    groups = {}
    for c, b in enumerate(bodies):
        chain = _chain(b, parent) if parent else [b]
        lat = [x for x in chain if side_key(x) is not None]
        key = lat[-1] if lat else b               # topmost lateralised body
        g = groups.setdefault(key, dict(name=key, contacts=[], side=None, depth=None))
        g["contacts"].append(c)
        sk = side_key(key)
        g["side"] = sk[1] if sk else None
        if key in chain:
            g["depth"] = len(chain) - 1 - chain.index(key)
    out = list(groups.values())
    for g in out:
        g["root_body"] = g["name"]
    # Readable names for the common layouts. A quadruped: two limb types,
    # each with a right and a left limb; the type attached closer to the root
    # body (normally the pelvis) is "hind". A biped: one type -> "leg".
    depths = sorted({g["depth"] for g in out if g["depth"] is not None})
    sides = sorted(str(g["side"]) for g in out)
    if len(out) == 4 and len(depths) == 2 and sides == ["l", "l", "r", "r"] and \
            all(sum(1 for g in out if g["depth"] == dp) == 2 for dp in depths):
        for g in out:
            g["name"] = f"{'hind' if g['depth'] == depths[0] else 'fore'}_{g['side']}"
    elif len(out) == 2 and sides == ["l", "r"] and len(depths) == 1:
        for g in out:
            g["name"] = f"leg_{g['side']}"
    return out


def _vis_points(model, Q):
    """Stick-figure points (n, k, 3) and the segments joining them."""
    import jax.numpy as jnp

    from biosym.ocp import utils

    from . import stickfigure as sf
    nb = len(model.dicts.get("bodies", []) or [])
    ns = len(model.dicts.get("sites", []) or [])
    fk = model.run["FK_vis"]
    pts = []
    for q in np.asarray(Q, dtype=float):
        st = utils.fill_model_states(model, model.opt_states.replace(q=jnp.asarray(q)))
        st = sf._pad_state_for_fk(model, st)
        P = np.asarray(fk(st, model.default_constants))
        pts.append(P[:nb + ns] if nb else P)
    pts = np.stack(pts)
    case, axes = sf._detect_case(pts[0][:nb] if nb else pts[0], model)
    conn = np.asarray(sf._gather_connections(model, nb)).reshape(-1, 2)
    segs = [(int(a), int(b)) for a, b in conn if a < pts.shape[1] and b < pts.shape[1]]
    return dict(points=pts, segments=segs,
                plane=list(axes)[:2] if case == "2D" else [0, 1], case=case)


# ======================================================================
# pieces
# ======================================================================
def _split_solution(solution):
    if hasattr(solution, "states"):
        return solution.states, getattr(solution, "globals", None)
    if isinstance(solution, tuple) and len(solution) == 2:
        return solution
    return solution, None


def _scalar(v):
    try:
        a = np.asarray(v, dtype=float)
        return float(a) if a.size == 1 else None
    except Exception:
        return None


def _guess_osim(model):
    for attr in ("osim_file", "model_file", "file", "path"):
        v = getattr(model, attr, None)
        if isinstance(v, str) and v.lower().endswith(".osim"):
            return v
    return None


def _coordinate_kinds(model, names):
    """Classify coordinates by named joints, then by translation suffixes.

    Parameters
    ----------
    model : BiosymModel
        Model containing named joint definitions.
    names : sequence of str
        Coordinate names, with optional ``q_`` prefixes.

    Returns
    -------
    list of str
        ``rot`` or ``trans`` in the requested coordinate order.
    """
    joints = safe(lambda: model.dicts["joints"], []) or []
    types = {str(j.get("name", "")).removeprefix("q_"): str(j.get("type", "")).lower() for j in joints}
    return [
        "trans"
        if types.get(str(name).removeprefix("q_"), "slide" if name.endswith(TRANSLATION_SUFFIXES) else "hinge")
        in ("slide", "prismatic", "translational")
        else "rot"
        for name in names
    ]


def _fill_states(model, states):
    from biosym.ocp import utils
    return utils.fill_model_states(model, states)


def _node(s_full, k):
    return s_full[k] if np.asarray(s_full.q).ndim > 1 else s_full


def _collect_actuators(d, model, states, s_full):
    """Controls, actuator names, and generalized forces on the coordinates."""
    acts = getattr(model, "actuators", None)
    A = as_2d(getattr(states, "actuator_model", None), d.n)
    d.controls = A
    d.actuator_names = None
    d.optimal_force = None
    d.control_bounds = None
    d.gen_force = None
    d.activations = d.activation_names = None
    if acts is None or A is None:
        return
    names = safe(lambda: list(acts.actuators.keys())) or \
        safe(lambda: list(acts.state_vector)) or [f"act_{i}" for i in range(A.shape[1])]
    d.actuator_names = names[:A.shape[1]] if len(names) >= A.shape[1] else \
        names + [f"act_{i}" for i in range(len(names), A.shape[1])]
    of = getattr(acts, "optimal_force", None)
    d.optimal_force = None if of is None else np.asarray(of, dtype=float).ravel()
    b = safe(lambda: acts.bounds["states"])
    if b is not None:
        d.control_bounds = (np.asarray(b["min"], float).ravel(),
                            np.asarray(b["max"], float).ravel())

    # Muscle activations, when the actuator model exposes them.
    idx_a = safe(lambda: np.asarray(acts.idx["a"], dtype=int).ravel())
    if idx_a is not None and idx_a.size and idx_a.max() < A.shape[1]:
        d.activations = A[:, idx_a]
        mn = safe(lambda: list(acts.names), [])
        d.activation_names = mn if len(mn) == idx_a.size else \
            [f"muscle_{i}" for i in range(idx_a.size)]

    # Generalized force per coordinate from the actuator model itself, so
    # optimal_force and any actuator -> joint mapping are applied exactly as
    # in the dynamics. Batched first (torque actuators), per node otherwise.
    nq = len(d.coord_names)
    gf = safe(lambda: np.asarray(acts.forward(SimpleNamespace(actuator_model=A), None, model)))
    if gf is None or gf.shape != (d.n, nq):
        gf = None
        if s_full is not None:
            rows = []
            for k in range(d.n):
                r = safe(lambda k=k: np.asarray(acts.forward(
                    _node(s_full, k), model.default_constants, model)).ravel())
                if r is None or r.size < nq:
                    rows = None
                    break
                rows.append(r[:nq])
            gf = np.stack(rows) if rows else None
    d.gen_force = gf
    if gf is None:
        d.warnings.append("actuator generalized forces unavailable: joint power, "
                          "work and kinetics plots are skipped")


_RAW_FIELDS = (("tau", ("tau", "forces")), ("ext_forces", ("ext_forces",)),
               ("ext_torques", ("ext_torques",)), ("gc_model", ("gc_model", "contact_model")))


def _raw_states(model, states, n):
    """{field: (names, (n, k) array)} for the non-kinematic state fields."""
    out = {}
    for field, sources in _RAW_FIELDS:
        X = as_2d(getattr(states, field, None), n)
        if X is None or X.size == 0 or X.shape[1] == 0:
            continue
        names = None
        for src in sources:
            obj = getattr(model, src, None)
            for attr in ("names", "state_vector"):
                cand = safe(lambda obj=obj, attr=attr: list(getattr(obj, attr)))
                if cand and len(cand) == X.shape[1]:
                    names = [str(c) for c in cand]
                    break
            if names is None and obj is not None and callable(getattr(obj, "get_states", None)):
                cand = safe(lambda obj=obj: list(obj.get_states()))
                if cand and len(cand) == X.shape[1]:
                    names = [str(c) for c in cand]
            if names:
                break
        out[field] = (names or [f"{field}_{i}" for i in range(X.shape[1])], X)
    return out


def _collect_muscle_forces(d, model, states):
    """Fiber and tendon force per muscle from the actuator model's own
    muscle_equations(states, constants, model) -> (f_ce, f_see, f_pee),
    when it has one (Hill-type muscle models). Forces in N, per node.
    """
    acts = getattr(model, "actuators", None) or getattr(model, "actuator_model", None)
    fn = getattr(acts, "muscle_equations", None)
    if not callable(fn):
        return
    if "Lce_dot" in (getattr(acts, "idx", None) or {}):
        # Lce_dot is its own state and is read internally.
        r = safe(lambda: fn(states, model.default_constants, model))
    else:
        # Hill2d/Millard2012: Lce_dot is derived, not a state. Approximate it from
        # the solved Lce trajectory by a central difference (one-sided at the
        # ends) -- good enough for reporting, unlike the OCP's exact
        # backward-Euler tie.
        def _with_derived_lce_dot():
            Lce = np.asarray(states.actuator_model[:, acts.idx["Lce"]], dtype=float)
            if Lce.shape[0] > 1 and d.h:
                Lce_dot = np.gradient(Lce, d.h, axis=0)
            else:
                Lce_dot = np.zeros_like(Lce)
            return fn(states, Lce_dot, model.default_constants, model)
        r = safe(_with_derived_lce_dot)
    if r is None:
        return
    f_ce, f_see = (np.asarray(r[0], float), np.asarray(r[1], float))
    n_mus = len(d.activation_names or []) or None

    def orient(F):
        F = np.atleast_2d(F)
        if n_mus and F.shape[0] == n_mus and F.shape[1] != n_mus:
            F = F.T
        return F[:d.n]
    d.muscle_force, d.tendon_force = orient(f_ce), orient(f_see)


def _collect_passive(model, s_full, n, nq):
    """Passive generalized forces per coordinate, total and by term."""
    pa = getattr(model, "passive_actuators", None)
    if pa is None or s_full is None or not safe(lambda: pa.get_actuated_joints(), []):
        return None
    tot, parts = [], {}
    has_parts = callable(getattr(pa, "components", None))
    for k in range(n):
        sk = _node(s_full, k)
        t = safe(lambda sk=sk: np.asarray(pa.forward(sk, model.default_constants, model)).ravel())
        if t is None or t.size < nq:
            return None
        tot.append(t[:nq])
        if has_parts:
            c = safe(lambda sk=sk: pa.components(sk, model.default_constants, model))
            if c is None:
                has_parts = False
                continue
            for name, v in c.items():
                parts.setdefault(name, []).append(np.asarray(v).ravel()[:nq])
    out = {"total": np.stack(tot)}
    if has_parts:
        out.update({k: np.stack(v) for k, v in parts.items()})
    return out


def _contact_members(model):
    cm = getattr(model, "contact_model", None) or getattr(model, "gc_model", None)
    if cm is None:
        return None, []
    return cm, list(getattr(cm, "models", None) or [cm])


def _collect_contacts(d, model, s_full, c_flat):
    """Per-geometry forces when the law exposes force_fn, else per body."""
    d.contact_level = None
    d.contact_names = d.contact_bodies = []
    d.contact_force = d.contact_pos = d.contact_moment = None
    d.contact_mu = None
    d.contact_model_type = None
    cm, members = _contact_members(model)
    if cm is None or s_full is None:
        return
    d.contact_model_type = type(cm).__name__

    # --- geometry level ---------------------------------------------------
    if all(hasattr(m, "force_fn") and hasattr(m, "pairs") for m in members) and c_flat is not None:
        names, bodies, mus, F, P = [], [], [], [], []
        ok = True
        for m in members:
            n_m, b_m = [], []
            for feature, other in m.pairs:
                n_m.append(feature.name)
                b_m.append(feature.parent_body)
                if other.parent_body != "ground_frame":
                    n_m.append(other.name)
                    b_m.append(other.parent_body)
            mu = float(getattr(m, "us", getattr(m, "mu", np.nan)))
            pt_fn = getattr(m, "app_fn", None) or getattr(m, "pos_fn", None)
            Fm, Pm = [], []
            for k in range(d.n):
                sf = safe(lambda k=k: np.asarray(_node(s_full, k).filter("model").flatten()))
                f = safe(lambda: np.asarray(m.force_fn(*sf, *c_flat)))
                p = safe(lambda: np.asarray(pt_fn(*sf, *c_flat)))
                if f is None or p is None or f.shape != (len(n_m), 3):
                    ok = False
                    break
                Fm.append(f)
                Pm.append(p)
            if not ok:
                break
            names += n_m
            bodies += b_m
            mus += [mu] * len(n_m)
            F.append(np.stack(Fm))
            P.append(np.stack(Pm))
        if ok and names:
            d.contact_level = "geometry"
            d.contact_names = unique_names(names)
            d.contact_bodies = bodies
            d.contact_mu = np.asarray(mus)
            d.contact_force = np.concatenate(F, axis=1)
            d.contact_pos = np.concatenate(P, axis=1)
            return

    # --- body level (any contact model with forward()) ---------------------
    bodies = safe(lambda: list(cm.get_bodies()), [])
    if not bodies:
        return
    F, M = [], []
    for k in range(d.n):
        r = safe(lambda k=k: cm.forward(_node(s_full, k), model.default_constants, model))
        if r is None:
            d.warnings.append("contact forces unavailable (contact model forward failed)")
            return
        F.append(np.asarray(r[0]).reshape(-1, 3))
        M.append(np.asarray(r[1]).reshape(-1, 3))
    d.contact_level = "body"
    d.contact_names = list(bodies)
    d.contact_bodies = list(bodies)
    d.contact_force = np.stack(F)
    d.contact_moment = np.stack(M)
    d.contact_mu = np.full(len(bodies), float(getattr(cm, "us", getattr(cm, "mu", np.nan))))


def _body_positions(model, s_full, n, body_names, want):
    """{body: (n, 3)} origin positions in ground from run['FK']."""
    fk = safe(lambda: model.run["FK"])
    if fk is None:
        return {}
    keep = [b for b in want if b in body_names]
    if not keep:
        return {}

    def materialise(sk):
        fills = {}
        for field, size in (("qdd", lambda: model.accs.n), ("tau", lambda: model.tau.n),
                            ("ext_forces", lambda: model.ext_forces.n),
                            ("ext_torques", lambda: model.ext_torques.n)):
            if getattr(sk, field, 0) is None:
                fills[field] = np.zeros(size())
        return sk.replace(**fills) if fills and hasattr(sk, "replace") else sk

    rows = []
    for k in range(n):
        sk = _node(s_full, k)
        pos = safe(lambda sk=sk: np.asarray(fk(materialise(sk), model.default_constants)).reshape(-1, 3))
        if pos is None or pos.shape[0] < len(body_names):
            return {}
        rows.append(pos[:len(body_names)])
    X = np.stack(rows)
    return {b: X[:, body_names.index(b)] for b in keep}


def _collect_bounds(d, ocp, model):
    """Per-node q and qd bounds, when the bound vectors can be located."""
    d.q_bounds = d.qd_bounds = None
    lo = up = None
    for src in (getattr(ocp, "problem", None), getattr(ocp, "nlp", None), ocp):
        if src is None:
            continue
        for a, b in (("lb", "ub"), ("x_L", "x_U"), ("lower_bound", "upper_bound")):
            l_, u_ = getattr(src, a, None), getattr(src, b, None)
            if l_ is not None and u_ is not None:
                lo, up = np.asarray(l_, float).ravel(), np.asarray(u_, float).ravel()
                break
        if lo is not None:
            break
    nvpn = safe(lambda: int(model.opt_states.size()))
    nq = len(d.coord_names)
    if lo is None or not nvpn or lo.size < d.n * nvpn:
        return
    # Node blocks are q, qd, ... with the node index varying slowest.
    ql = np.stack([lo[k * nvpn:k * nvpn + nq] for k in range(d.n)])
    qu = np.stack([up[k * nvpn:k * nvpn + nq] for k in range(d.n)])
    d.q_bounds = (ql, qu)
    if d.qd is not None:
        vl = np.stack([lo[k * nvpn + nq:k * nvpn + 2 * nq] for k in range(d.n)])
        vu = np.stack([up[k * nvpn + nq:k * nvpn + 2 * nq] for k in range(d.n)])
        d.qd_bounds = (vl, vu)


def _term_name(inst):
    return safe(lambda: inst._get_info().get("name") or type(inst).__name__, type(inst).__name__)


def _term_args(settings, kind):
    """Configured args per term, in setup order (for the problem description)."""
    blocks = settings.get(kind) if isinstance(settings, dict) else None
    out = []
    for b in blocks or []:
        if isinstance(b, dict):
            out.append(dict(name=b.get("name"), weight=b.get("weight"),
                            args=b.get("args") or {}))
    return out


def _objective_rows(ocp, solution, states, globals_):
    """[dict(name, weight, raw, weighted, args)] in problem order."""
    obj = getattr(ocp, "objective", None)
    cfg = _term_args(getattr(ocp, "settings", {}) or {}, "objectives")
    if obj is None or not getattr(obj, "_objectives", None):
        vals = getattr(solution, "objective_values", {}) or {}
        return [dict(name=n, weight=None, raw=None, weighted=float(v), args={})
                for n, v in vals.items()]
    names = unique_names([_term_name(i) for i in obj._objectives])
    rows = []
    for k, (name, fn, w) in enumerate(zip(names, obj.objective_functions, obj.weights)):
        raw = safe(lambda fn=fn: float(fn(states, globals_)), float("nan"))
        w = safe(lambda w=w: float(w), float("nan"))
        rows.append(dict(name=name, weight=w, raw=raw, weighted=w * raw,
                         args=cfg[k]["args"] if k < len(cfg) else {}))
    return rows


def _constraint_rows(ocp, solution, states, globals_):
    """[dict(name, g, cl, cu, instance, args)] in problem order."""
    cons = getattr(ocp, "constraints", None)
    cfg = _term_args(getattr(ocp, "settings", {}) or {}, "constraints")
    if cons is None or not getattr(cons, "_constraints", None):
        vals = getattr(solution, "constraint_values", {}) or {}
        return [dict(name=n, g=np.atleast_1d(np.asarray(v, float)), cl=None, cu=None,
                     instance=None, args={}) for n, v in vals.items()]
    c_vec = safe(lambda: np.asarray(cons.confun(states, globals_), dtype=float))
    m = safe(lambda: int(cons.ncon), 0)
    cl = np.asarray(getattr(cons, "cl", []), float).ravel()
    cu = np.asarray(getattr(cons, "cu", []), float).ravel()
    have = cl.size == m and cu.size == m
    insts = list(cons._constraints)
    names = unique_names([_term_name(i) for i in insts])
    # Constraints added automatically (dynamics, discretization, speed) have
    # no block in the setup file; match configured args by name, in order.
    cfg_by_name = {}
    for c in cfg:
        cfg_by_name.setdefault(c["name"], []).append(c)
    weights = list(getattr(cons, "weights", []) or [])
    rows = []
    for i, name in enumerate(names):
        a, b = cons.c_start[i], cons.c_start[i + 1]
        g = np.atleast_1d(c_vec[a:b]) if c_vec is not None else np.zeros(b - a)
        base = name.split("#")[0]
        c = cfg_by_name.get(base, [{}]).pop(0) if cfg_by_name.get(base) else {}
        w = safe(lambda i=i: float(weights[i])) if i < len(weights) else None
        rows.append(dict(name=name, g=g,
                         cl=cl[a:b] if have else np.zeros_like(g),
                         cu=cu[a:b] if have else np.zeros_like(g),
                         instance=insts[i], args=c.get("args") or {},
                         weight=w if w is not None else c.get("weight")))
    return rows


def _has_periodicity(ocp):
    cons = getattr(getattr(ocp, "constraints", None), "_constraints", None) or []
    return any("periodic" in _term_name(i).lower() for i in cons)


def _dynamics_step(Q, Qd):
    """Median of (q[k]-q[k-1]) / qd[k] over well-conditioned entries: the
    backward-Euler step the solution satisfies, or None.
    """
    if Q is None or Qd is None or Q.shape[0] < 2:
        return None
    dq, v = np.diff(Q, axis=0), Qd[1:]
    ok = np.abs(v) > 0.1 * np.abs(v).max()
    if not ok.any():
        return None
    h = np.median(dq[ok] / v[ok])
    return float(h) if np.isfinite(h) and h > 0 else None


def _detect_half_cycle(ocp):
    """True when periodicity is imposed with left/right symmetry."""
    cons = getattr(getattr(ocp, "constraints", None), "_constraints", None) or []
    for inst in cons:
        if "periodic" not in _term_name(inst).lower():
            continue
        for attr in ("symmetry", "use_symmetry", "symmetric"):
            v = getattr(inst, attr, None)
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
    for c in _term_args(getattr(ocp, "settings", {}) or {}, "constraints"):
        if "periodic" in str(c.get("name", "")).lower() and "symmetry" in c["args"]:
            return bool(c["args"]["symmetry"])
    return False
