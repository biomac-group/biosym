"""
Interactive 3D viewer for solved gait problems.

The geometry of an OpenSim model (``.vtp`` meshes referenced by its bodies) is
loaded once, expressed in the body frames, and moved every frame with the
model's own forward kinematics (:class:`BodyKinematics`). The browser does the
rendering (viser, three.js), so playback speed, orbiting and camera presets cost
nothing in Python.

Use it from a solved problem with ``ocp.view()``, or on a saved result from the
command line::

    biosym-view result.pkl --cycles 3

Without geometry files the model is drawn as a stick figure (body origins joined
to their parents).
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from biosym.results.data import _coordinate_kinds
from biosym.utils import useful_functions as uf
from biosym.utils.tracking_data import DEFAULT_ANGLE_ALIASES, TrackingData

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

    from biosym.model.model import BiosymModel


# ---------------------------------------------------------------------------
# meshes
# ---------------------------------------------------------------------------
def read_vtp(path):
    """
    Read an ASCII VTK PolyData file.

    Parameters
    ----------
    path : str or Path
        ``.vtp`` file with ``format="ascii"`` point and polygon arrays, as
        written by OpenSim.

    Returns
    -------
    tuple of numpy.ndarray
        Vertices ``(n, 3)`` float64 and triangle indices ``(m, 3)`` int64. Polygons
        with more than three corners are split into a fan.
    """
    root = ET.parse(path).getroot()
    piece = root.find(".//Piece")

    def array(parent, name=None):
        for da in piece.find(parent).iter("DataArray"):
            if name is None or da.get("Name") == name:
                if da.get("format", "ascii") != "ascii":
                    raise ValueError(f"{path}: only ASCII .vtp files are supported.")
                return np.array(da.text.split(), dtype=float)
        raise ValueError(f"{path}: no {parent}/{name} array.")

    points = array("Points").reshape(-1, 3)
    connectivity = array("Polys", "connectivity").astype(int)
    offsets = array("Polys", "offsets").astype(int)
    faces, start = [], 0
    for end in offsets:
        poly = connectivity[start:end]
        faces += [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]
        start = end
    return points, np.array(faces, dtype=int).reshape(-1, 3)


def load_model_meshes(osim_file, geometry_dir, skip=("checkered_floor",)):
    """
    Meshes of an OpenSim 3.x model, in the frame of the body they belong to.

    Parameters
    ----------
    osim_file : str or Path
        Model file, OpenSim 3.x (each ``Body`` lists ``DisplayGeometry`` entries
        with ``geometry_file``, ``transform`` -- three body-fixed XYZ rotations in
        rad, then three translations -- and ``scale_factors``) or 4.x
        (``attached_geometry`` / ``Mesh`` with ``mesh_file`` and
        ``scale_factors``, attached to the body itself).
    geometry_dir : str or Path
        Folder holding the ``.vtp`` files.
    skip : iterable of str
        Geometry names (without extension) to leave out.

    Returns
    -------
    list of dict
        ``name``, ``body``, ``vertices`` (float32, body frame, scaled and
        transformed), ``faces`` (int32).
    """
    geometry_dir = Path(geometry_dir)
    root = ET.parse(osim_file).getroot()
    meshes = []

    def add(body_name, fname, scale, transform):
        fname = (fname or "").strip()
        if not fname or Path(fname).stem in skip or not (geometry_dir / fname).exists():
            return
        v, f = read_vtp(geometry_dir / fname)
        R = uf.rotation_matrix_xyz(transform[:3])
        v = (v * scale) @ np.asarray(R).T + transform[3:]
        meshes.append({"name": Path(fname).stem, "body": body_name,
                       "vertices": v.astype(np.float32), "faces": f.astype(np.int32)})

    def floats(text, default):
        return np.array((text or default).split(), dtype=float)

    for body in root.iter("Body"):
        # OpenSim 3.x: VisibleObject / DisplayGeometry, with its own transform.
        vis = body.find("VisibleObject")
        if vis is not None:
            body_scale = floats(vis.findtext("scale_factors"), "1 1 1")
            for dg in vis.iter("DisplayGeometry"):
                add(body.get("name"), dg.findtext("geometry_file"),
                    floats(dg.findtext("scale_factors"), "1 1 1") * body_scale,
                    floats(dg.findtext("transform"), "0 0 0 0 0 0"))
        # OpenSim 4.x: attached_geometry / Mesh, expressed in the body frame
        # (socket_frame ".." is the body itself).
        for mesh in body.findall("attached_geometry/Mesh"):
            frame = (mesh.findtext("socket_frame") or "..").strip()
            if frame not in ("..", "", "/bodyset/" + str(body.get("name"))):
                continue          # attached to an offset frame; not supported
            add(body.get("name"), mesh.findtext("mesh_file"),
                floats(mesh.findtext("scale_factors"), "1 1 1"), np.zeros(6))
    return meshes


# ---------------------------------------------------------------------------
# poses
# ---------------------------------------------------------------------------
def body_poses(model, q):
    """
    Pose of every body for every frame, from the model's forward kinematics.

    Parameters
    ----------
    model : BiosymModel
        Built model (contact kinematics must be available).
    q : array-like
        Coordinates ``(frames, n_q)`` in the model's coordinate order.

    Returns
    -------
    tuple
        Body names, rotations ``(frames, bodies, 3, 3)`` (body to ground) and
        origins ``(frames, bodies, 3)``.
    """
    import jax
    import jax.numpy as jnp

    from biosym.model.contact.body_kinematics import BodyKinematics

    kin = BodyKinematics(model)
    consts = jnp.asarray(model.default_constants.filter("model").to_array())
    R, p = jax.jit(jax.vmap(lambda qq: kin.poses(qq, consts)))(jnp.asarray(q))
    return list(kin.body_names), np.asarray(R), np.asarray(p)


def pelvis_height_check(model, q):
    """Origin of the pelvis in the ground frame, for a quick sanity check."""
    names, _, p = body_poses(model, q)
    return p[:, names.index("pelvis")]


# ---------------------------------------------------------------------------
# geometry lookup and motion
# ---------------------------------------------------------------------------
def find_geometry_dir(osim_file, geometry_dir=None):
    """
    Folder holding the ``.vtp``/mesh files of a model.

    Parameters
    ----------
    osim_file : str or Path or None
        The model file.
    geometry_dir : str or Path, optional
        Explicit folder; wins over everything else.

    Returns
    -------
    Path or None
        The first existing folder among the explicit one, ``$BIOSYM_GEOMETRY_DIR``,
        ``<model folder>/Geometry`` and ``<model folder>/../Geometry``; None when
        there is none (the viewer then draws a stick figure).
    """
    candidates = [geometry_dir, os.environ.get("BIOSYM_GEOMETRY_DIR")]
    if osim_file:
        folder = Path(osim_file).resolve().parent
        candidates += [folder / "Geometry", folder.parent / "Geometry"]
    for c in candidates:
        if c and Path(c).is_dir():
            return Path(c)
    return None


def pelvis_drift(pelvis):
    """
    Horizontal travel to subtract from a motion so that the pelvis stays put.

    The pelvis path loses its straight start-to-end line and its mean: it still sways with the
    gait, but is centred on the origin and ends where it started.

    Parameters
    ----------
    pelvis : numpy.ndarray
        Pelvis origin per frame ``(frames, 3)``, y up.

    Returns
    -------
    numpy.ndarray
        ``(frames, 3)`` offsets in x and z (y is 0); subtract them from every body position.
    """
    xz = np.asarray(pelvis, float)[:, [0, 2]]
    t = np.linspace(0.0, 1.0, len(xz))[:, None]
    sway = xz - (xz[:1] + (xz[-1:] - xz[:1]) * t)
    sway = sway - sway.mean(axis=0)
    shift = np.zeros((len(xz), 3))
    shift[:, [0, 2]] = xz - sway
    return shift


def contact_spheres(model):
    """
    Contact spheres of a model's ground contact.

    Parameters
    ----------
    model : BiosymModel

    Returns
    -------
    list of dict
        One ``{"body", "pos", "radius", "name"}`` per sphere attached to a body (``pos`` in
        the body frame); empty when the model has no sphere contact.
    """
    contact = getattr(model, "contact_model", None) or getattr(model, "gc_model", None)
    if contact is None:
        return []
    spheres, seen = [], set()
    for member in getattr(contact, "models", None) or [contact]:
        for g in getattr(member, "geometries", []):
            radius = float(g.get_radius()) if hasattr(g, "get_radius") else 0.0
            if radius > 0.0 and g.parent_body != "ground_frame" and id(g) not in seen:
                seen.add(id(g))
                spheres.append({"body": g.parent_body, "pos": np.asarray(g.local_pos, float),
                                "radius": radius, "name": g.name})
    return spheres


def muscle_paths(osim_file):
    """
    Muscle lines of action from the path points of an OpenSim file.

    Parameters
    ----------
    osim_file : str or Path
        OpenSim model with muscles whose ``GeometryPath`` lists ``PathPoint`` elements (and
        ``ConditionalPathPoint`` elements) in the ``PathPointSet``.

    Returns
    -------
    list of dict
        One ``{"name", "bodies", "points"}`` per muscle, in file order and without the
        template muscle ``default``: the body of each path point and its location in that body's
        frame ``(n_points, 3)``. ``MovingPathPoint`` elements (location driven by a coordinate) are
        skipped, so the line runs between their neighbours; wrapping surfaces are ignored.
    """
    import xml.etree.ElementTree as ET

    out = []
    for el in ET.parse(osim_file).getroot().iter():
        name = el.get("name")
        if not el.tag.endswith("Muscle") or name in (None, "default"):
            continue
        bodies, points = [], []
        for pt in el.findall(".//PathPointSet/objects/*"):
            if pt.tag not in ("PathPoint", "ConditionalPathPoint"):
                continue
            body = (pt.findtext("socket_parent_frame") or pt.findtext("body") or "").strip().rsplit("/", 1)[-1]
            loc = pt.findtext("location")
            if body and loc:
                bodies.append(body)
                points.append([float(v) for v in loc.split()])
        if len(points) >= 2:
            out.append({"name": name, "bodies": bodies, "points": np.asarray(points)})
    return out


def load_model_visuals(path):
    """
    Meshes and muscle lines of a model that comes with its own visuals file (not an OpenSim ``.osim``).

    Parameters
    ----------
    path : str or Path
        ``.npz`` file named by ``additional_parameters.visuals.file`` of the model yaml, with the arrays
        ``mesh_names``, ``mesh_bodies``, ``mesh_v_end``, ``mesh_f_end`` (cumulative ends), ``vertices`` (body frame),
        ``faces`` (local to each mesh), ``muscle_names``, ``muscle_end`` (cumulative ends), ``point_bodies`` and ``points``
        (path points in their body frames).

    Returns
    -------
    tuple
        ``(meshes, muscles)`` in the formats of `load_model_meshes` and `muscle_paths`; the muscles keep the order of the
        file, which is the order of the model's muscles.
    """
    z = np.load(path, allow_pickle=False)
    meshes = []
    for i, (name, body) in enumerate(zip(z["mesh_names"], z["mesh_bodies"])):
        v0, v1, f0, f1 = z["mesh_v_end"][i], z["mesh_v_end"][i + 1], z["mesh_f_end"][i], z["mesh_f_end"][i + 1]
        meshes.append({"name": str(name), "body": str(body), "vertices": z["vertices"][v0:v1],
                       "faces": z["faces"][f0:f1]})
    muscles = []
    for i, name in enumerate(z["muscle_names"]):
        a, b = z["muscle_end"][i], z["muscle_end"][i + 1]
        bodies, points = [str(x) for x in z["point_bodies"][a:b]], z["points"][a:b].astype(float)
        if len(points) < 2:      # keeps the muscle order (and so the activation columns); drawn as a point
            bodies, points = (bodies or [str(z["mesh_bodies"][0])]) * 2, np.zeros((2, 3)) if not len(points) else np.repeat(points, 2, axis=0)
        muscles.append({"name": str(name), "bodies": bodies, "points": points})
    return meshes, muscles


def periodic_symmetry(settings):
    """
    Whether a saved problem is a half cycle, and which coordinates its mirror negates.

    Parameters
    ----------
    settings : dict or None
        The problem settings saved with a result (third entry of the pickle).

    Returns
    -------
    tuple
        ``(symmetric, mirror_negate)`` of its periodicity constraint; ``(False, None)`` when
        there is none.
    """
    for constraint in (settings or {}).get("constraints", []) or []:
        if constraint.get("name") == "periodicity":
            args = constraint.get("args", {}) or {}
            return bool(args.get("symmetry", False)), args.get("mirror_negate")
    return False, None


def expand_half_cycle(q, names, mirror_negate=None):
    """
    Full gait cycle of a half-cycle solution.

    A half cycle ends in the left/right mirror image of where it starts (the periodicity
    constraint ``x_0 = M x_end``); the second half of the stride is therefore the first one
    mirrored: left and right coordinates swapped, the ``mirror_negate`` coordinates
    (and nothing else) sign-flipped, and ``pelvis_tx`` carried on by one more half-cycle
    distance.

    Parameters
    ----------
    q : numpy.ndarray
        Half-cycle coordinates ``(nodes, n_q)``; the last node is the mirrored first one.
    names : sequence of str
        Coordinate names in column order, with or without the ``q_`` prefix.
    mirror_negate : iterable of str, optional
        Coordinates that change sign under the mirror, as in the periodicity constraint.

    Returns
    -------
    numpy.ndarray
        ``(2 (nodes - 1) + 1, n_q)``: the full cycle, closed by its first node one stride on.
    """
    from biosym.constraints.periodicity import _mirror_name

    names = [str(n).removeprefix("q_") for n in names]
    flip = {str(n).removeprefix("q_") for n in (mirror_negate or [])}
    unknown = flip - set(names)
    if unknown:
        raise ValueError(f"mirror_negate: not coordinates of this model: {sorted(unknown)}")
    perm = [names.index(_mirror_name(n)) if _mirror_name(n) in names else i for i, n in enumerate(names)]
    sign = np.array([-1.0 if n in flip else 1.0 for n in names])
    tx = names.index("pelvis_tx") if "pelvis_tx" in names else None
    half = q[-1, tx] - q[0, tx] if tx is not None else 0.0
    second = sign * q[:-1][:, perm]
    closing = q[:1].copy()
    if tx is not None:
        second[:, tx] += half
        closing[0, tx] += 2.0 * half
    return np.concatenate([q[:-1], second, closing])


def _mirror_columns(names):
    """Column permutation that swaps each muscle with its left/right partner."""
    from biosym.constraints.periodicity import _mirror_name

    return [names.index(_mirror_name(n)) if _mirror_name(n) in names else i for i, n in enumerate(names)]


def contact_wrench(states, model):
    """
    Contact wrench of every contact body per node, in body weights.

    Parameters
    ----------
    states : States
        States of a solution; the contact states ``gc_model`` carry the loads of an implicit contact law.
    model : BiosymModel
        Provides the contact model (``gc_model``).

    Returns
    -------
        ``(wrench, bodies)``: force and moment about the body origin ``(nodes, bodies, 6)`` in the ground frame (body
        weights and body weights times metres) and the names of the bodies; ``(None, None)`` when the model has no
        implicit contact law or the solution no contact states.
    """
    contact = getattr(model, "gc_model", None)
    gc = getattr(states, "gc_model", None)
    if contact is None or gc is None or not hasattr(contact, "_wrench"):
        return None, None
    gc = np.asarray(gc, dtype=float)
    if gc.ndim != 2 or gc.shape[1] != len(contact.bodies) * contact._n_per_body:
        return None, None
    return np.asarray(contact._wrench(gc), dtype=float), [str(b) for b in contact.bodies]


def mirror_wrench(wrench, bodies):
    """
    Contact wrench of the left/right mirrored motion (mirror plane ``z = 0``).

    Parameters
    ----------
    wrench : numpy.ndarray
        ``(nodes, bodies, 6)``, force then moment.
    bodies : sequence of str
        Body names in column order; each body takes the place of its left/right partner.

    Returns
    -------
        The mirrored wrench: ``z`` of the force and ``x``, ``y`` of the moment change sign.
    """
    from biosym.constraints.periodicity import _mirror_name

    perm = [bodies.index(_mirror_name(b)) if _mirror_name(b) in bodies else i for i, b in enumerate(bodies)]
    return np.asarray(wrench)[:, perm] * np.array([1.0, 1.0, -1.0, -1.0, -1.0, 1.0])


FOOT_BODIES = ("calcn", "talus", "toes", "toe", "foot", "heel")


def foot_groups(bodies):
    """
    Group contact bodies into the units that get one force vector each.

    The bodies of a foot (``calcn``, ``talus``, ``toes``, ``toe``, ``foot`` or ``heel`` with the suffix ``_r`` or
    ``_l``) form one group per side. Every other contact body, for example a hand, is a group of its own, so each
    hand gets its own force vector.

    Parameters
    ----------
    bodies : sequence of str
        Contact body names, e.g. ``["calcn_r", "toes_r", "calcn_l", "toes_l", "hand_r", "hand_l"]``.

    Returns
    -------
        A list of ``(name, indices)``: ``"right"`` and ``"left"`` for the foot bodies of each side, the body name
        for any other body; groups in order of first appearance.
    """
    groups = {}
    for i, b in enumerate(bodies):
        name = str(b)
        base, suffix = name[:-2], name[-2:]
        if suffix in ("_r", "_l") and base.lower() in FOOT_BODIES:
            key = "right" if suffix == "_r" else "left"
        else:
            key = name
        groups.setdefault(key, []).append(i)
    return list(groups.items())


def foot_forces(wrench, positions, bodies, threshold=0.02):
    """
    Ground reaction force and centre of pressure of every foot and of every other contact body (see `foot_groups`).

    The force of a foot is the sum over its contact bodies. Its centre of pressure is the point on the ground plane
    (``y = 0``) about which the summed moment is zero: ``x = M_z / F_y`` and ``z = -M_x / F_y`` with the moment taken
    about the world origin, which equals the force-weighted mean of the contact points for normal forces. With no
    vertical force the foot's body origins are used.

    Parameters
    ----------
    wrench : numpy.ndarray
        Force and moment about the body origins ``(frames, bodies, 6)`` in body weights (see `contact_wrench`).
    positions : numpy.ndarray
        Body origins ``(frames, bodies, 3)`` in metres, in the same body order as ``wrench``.
    bodies : sequence of str
        Names of the contact bodies.
    threshold : float, optional
        A foot whose force is below this many body weights is not loaded. Default 0.02.

    Returns
    -------
        A dict with ``names`` (foot names), ``origin`` ``(frames, feet, 3)`` the centre of pressure in metres,
        ``force`` ``(frames, feet, 3)`` in body weights and ``visible`` ``(frames, feet)`` (force above ``threshold``).
    """
    wrench = np.asarray(wrench, dtype=float)
    positions = np.asarray(positions, dtype=float)
    names, origin, force = [], [], []
    for name, idx in foot_groups(bodies):
        f = wrench[:, idx, :3]
        total = f.sum(axis=1)
        mean = positions[:, idx].mean(axis=1)
        moment = (wrench[:, idx, 3:] + np.cross(positions[:, idx], f)).sum(axis=1)
        fy = total[:, 1]
        safe = np.where(np.abs(fy) > 1e-6, fy, 1.0)
        cop = np.stack([moment[:, 2] / safe, np.zeros_like(fy), -moment[:, 0] / safe], axis=1)
        ok = (np.abs(fy) > threshold) & (np.linalg.norm(cop - mean, axis=1) < 0.4)
        names.append(name)
        origin.append(np.where(ok[:, None], cop, mean))
        force.append(total)
    force = np.stack(force, axis=1)
    return {"names": names, "origin": np.stack(origin, axis=1), "force": force,
            "visible": np.linalg.norm(force, axis=2) > threshold}


def arrow_mesh(base, vector, shaft_radius=0.011, head_radius=0.034, head_length=0.1, sides=8):
    """
    Triangle mesh of arrows (thin shaft, cone head) with a fixed topology, for both viewers.

    Parameters
    ----------
    base : numpy.ndarray
        Arrow tails ``(n, 3)``.
    vector : numpy.ndarray
        Arrow vectors ``(n, 3)`` in metres; the arrow ends at ``base + vector``. A zero vector collapses the arrow to
        a point. The head shrinks with arrows shorter than 2.5 head lengths.
    shaft_radius, head_radius, head_length : float, optional
        Dimensions in metres.
    sides : int, optional
        Corners of the cross-section. Default 8.

    Returns
    -------
        ``(vertices, faces)``: ``(n * (3 * sides + 1), 3)`` and ``(n * 5 * sides, 3)``; the vertices of an arrow are the
        shaft ring at the tail, the shaft ring at the head's base, the head ring and the tip.
    """
    base = np.atleast_2d(np.asarray(base, dtype=float))
    vec = np.atleast_2d(np.asarray(vector, dtype=float))
    n = len(base)
    length = np.linalg.norm(vec, axis=1, keepdims=True)
    d = vec / np.maximum(length, 1e-12)
    ref = np.where(np.abs(d[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    u = np.cross(d, ref)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    v = np.cross(d, u)
    h = np.minimum(head_length, 0.4 * length)                                   # (n, 1)
    shrink = np.clip(h / head_length, 0.0, 1.0)
    ang = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    circle = np.cos(ang)[None, :, None] * u[:, None, :] + np.sin(ang)[None, :, None] * v[:, None, :]    # (n, s, 3)
    on = (length > 1e-9)[:, :, None]
    neck = base + d * (length - h)
    rings = [base[:, None] + circle * shaft_radius * shrink[:, :, None] * on,
             neck[:, None] + circle * shaft_radius * shrink[:, :, None] * on,
             neck[:, None] + circle * head_radius * shrink[:, :, None] * on]
    tip = base + vec
    vertices = np.concatenate(rings + [tip[:, None]], axis=1).reshape(-1, 3)
    k = np.arange(sides)
    k1 = (k + 1) % sides
    quad = lambda a, b: np.concatenate([np.stack([a + k, a + k1, b + k1], 1), np.stack([a + k, b + k1, b + k], 1)])
    per = np.concatenate([quad(0, sides),                                        # shaft
                          quad(sides, 2 * sides),                                # annulus under the head
                          np.stack([2 * sides + k, 2 * sides + k1, np.full(sides, 3 * sides)], 1)])     # cone
    faces = (np.arange(n)[:, None, None] * (3 * sides + 1) + per[None]).reshape(-1, 3)
    return vertices, faces


def _muscle_activation(states, model):
    """Muscle activations ``(nodes, n_muscles)`` and names of a solution, or ``(None, None)``.

    The muscle member of the model's actuator model gives the names (its order) and the columns of the activations
    (``idx["a"]``, offset by the member's start in a composite actuator block). Models without such a member fall back to
    the layout of an OpenSim file, ``[Lce, a, e]`` of every muscle in file order; anything else gives no activation.
    """
    block = getattr(states, "actuator_model", None)
    if block is None or np.ndim(block) != 2:
        return None, None
    actuator = getattr(model, "actuator_model", None)
    for member in getattr(actuator, "models", None) or ([actuator] if actuator is not None else []):
        idx = getattr(member, "idx", None)
        names = getattr(member, "names", None)
        if idx is not None and "a" in idx and names is not None and hasattr(member, "muscle_constants"):
            cols = getattr(member, "_state_start", 0) + np.asarray(idx["a"], dtype=int)
            if cols.max() < np.shape(block)[1]:
                return np.clip(np.asarray(block, dtype=float)[:, cols], 0.0, 1.0), list(names)
    osim = getattr(model, "osim_file", None)
    if osim is None:
        return None, None
    names = [m["name"] for m in muscle_paths(osim)]
    n = len(names)
    if n == 0 or np.shape(block)[1] < 3 * n:
        return None, None
    return np.clip(np.asarray(block, dtype=float)[:, n:2 * n], 0.0, 1.0), names


def motion_from_solution(solution, model, cycles=1, settings=None):
    """
    Coordinates and times of a solution, tiled over several periodic cycles.

    A half-cycle solution (a periodicity constraint with ``symmetry: true`` in
    ``settings``) is first expanded to the full cycle with :func:`expand_half_cycle`.

    Parameters
    ----------
    solution : Solution or tuple or str or Path
        The object returned by ``Collocation.solve``, a ``(states, globals)``
        pair, or the path of a pickle written through ``settings.output.file``.
    model : BiosymModel
        Provides the coordinate order.
    cycles : int
        Number of repetitions. Each one starts one stride (the travelled distance
        of ``pelvis_tx`` over the cycle) further along.
    settings : dict, optional
        The problem settings saved with the result; decide whether the solution is a half cycle.

    Returns
    -------
    tuple
        Coordinates ``(frames, n_q)``, times ``(frames,)`` and a dict with
        ``dur``, ``speed`` and ``nnodes``; for a model with an OpenSim file whose muscles
        match the solution it also has ``activation`` ``(frames, n_muscles)`` and
        ``muscle_names`` (file order); for an implicit contact law it has ``wrench`` ``(frames, bodies, 6)`` (contact
        force and moment about the body origins, body weights) and ``wrench_bodies``.
        ``source_q``, ``source_nnodes`` and ``source_dur`` retain the original
        tracked interval before mirroring and repetition.
    """
    if isinstance(solution, (str, Path)):
        with open(solution, "rb") as f:
            solution = pickle.load(f)[0]
    states, globals_ = (solution.states, solution.globals) if hasattr(solution, "states") else solution
    q = np.asarray(states.q, dtype=float)
    n = len(q)
    dur = float(np.ravel(globals_.dur)[0]) if globals_ is not None else float(n)
    source_nnodes, source_dur, source_q = n, dur, q.copy()
    speed = float(np.linalg.norm(np.ravel(globals_.speed))) if globals_ is not None else 0.0
    h = dur / max(n - 1, 1)
    act, muscle_names = _muscle_activation(states, model)
    wrench, wrench_bodies = contact_wrench(states, model)
    symmetric, negate = periodic_symmetry(settings)
    if symmetric and n > 1:
        q = expand_half_cycle(q, model.coordinates.names, negate)
        if act is not None:
            act = np.concatenate([act[:-1], act[:-1][:, _mirror_columns(muscle_names)], act[:1]])
        if wrench is not None:
            wrench = np.concatenate([wrench[:-1], mirror_wrench(wrench[:-1], wrench_bodies), wrench[:1]])
        n, dur = len(q), 2.0 * dur
    names = [str(c).removeprefix("q_") for c in model.coordinates.names]
    stride = np.zeros(q.shape[1])
    if n > 1 and "pelvis_tx" in names:
        tx = names.index("pelvis_tx")
        stride[tx] = q[-1, tx] - q[0, tx]
    blocks = []
    for c in range(max(int(cycles), 1)):
        blocks.append((q[:-1] if n > 1 else q) + stride * c)
    if n > 1:
        blocks.append(q[-1:] + stride * (len(blocks) - 1))
    q_all = np.concatenate(blocks)
    meta = {"dur": dur, "speed": speed, "nnodes": n,
            "source_nnodes": source_nnodes, "source_dur": source_dur, "source_q": source_q}
    if act is not None:
        meta["activation"] = np.concatenate([act[:-1]] * len(blocks[:-1]) + [act[-1:]]) if n > 1 else act
        meta["muscle_names"] = muscle_names
    if wrench is not None and len(wrench) == n:
        meta["wrench"] = np.concatenate([wrench[:-1]] * len(blocks[:-1]) + [wrench[-1:]]) if n > 1 else wrench
        meta["wrench_bodies"] = wrench_bodies
    return q_all, np.arange(len(q_all)) * h, meta


# ---------------------------------------------------------------------------
# viewer
# ---------------------------------------------------------------------------
def _quat(R):
    from viser.transforms import SO3

    return SO3.from_matrix(R).wxyz


def _plot_coordinates(names: list[str], coordinates: str | Sequence[str] | None) -> list[str]:
    """Select initial plots from model coordinate names.

    Parameters
    ----------
    names : list of str
        Available model coordinate names without ``q_`` prefixes.
    coordinates : str or sequence of str or None
        Initial selection. None selects hip, knee, and ankle where available.

    Returns
    -------
    list of str
        Validated coordinate names in plot order.
    """
    if coordinates is None:
        canonical = {DEFAULT_ANGLE_ALIASES.get(name, name): name for name in names}
        selected = [
            next((canonical[joint + side] for side in ("_r", "_l", "") if joint + side in canonical), None)
            for joint in ("hip_flexion", "knee_angle", "ankle_angle")
        ]
        return [name for name in selected if name is not None] or names[:3]
    selected = [
        str(name).removeprefix("q_") for name in ([coordinates] if isinstance(coordinates, str) else coordinates)
    ]
    unknown = set(selected) - set(names)
    if unknown:
        raise ValueError(f"Unknown plot coordinates: {sorted(unknown)}")
    return selected


def prepare_joint_angles(
    model: BiosymModel,
    q: ArrayLike,
    meta: dict,
    settings: dict | None = None,
    tracking_data: TrackingData | None = None,
    *,
    coordinates: str | Sequence[str] | None = None,
) -> dict | None:
    """Prepare model coordinate curves and matching experimental measurements.

    Parameters
    ----------
    model : BiosymModel
        Model defining coordinate names and joint types.
    q : array-like
        Viewer coordinates, including mirrored and repeated frames.
    meta : dict
        Interval metadata returned by :func:`motion_from_solution`.
    settings : dict or None
        Collocation settings containing periodicity and angle mappings.
    tracking_data : TrackingData or None
        Preprocessed measurements shared with the tracking objective.
    coordinates : str or sequence of str or None
        Initially plotted model coordinates, with optional ``q_`` prefixes.
        Defaults to hip, knee, and ankle on the right, falling back to the left
        or the first three available coordinates. Every coordinate remains
        selectable in the viewer.

    Returns
    -------
    dict or None
        Axis, initial selection, and curves keyed by model coordinate name.
        Rotations use degrees and translations use metres. Missing references
        contain NaNs. Single-frame motions return None.
    """
    settings = settings or {}
    cycle_nodes = int(meta["nnodes"])
    if cycle_nodes < 2:
        return None
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or len(q) < cycle_nodes or q.shape[1] != len(model.coordinates.names):
        raise ValueError("Viewer coordinates must contain a complete interval in model coordinate order.")
    names = [str(name).removeprefix("q_") for name in model.coordinates.names]
    selected = _plot_coordinates(names, coordinates)
    if not selected:
        return None

    symmetric, negate = periodic_symmetry(settings)
    segmented = tracking_data is not None and tracking_data.segment_gait_cycle
    half_reference = tracking_data is not None and tracking_data.gait_cycle in ("half", "gait_cycle_half")
    mirrored = symmetric and segmented and half_reference
    source_nodes = int(meta.get("source_nnodes", (cycle_nodes + 1) // 2 if symmetric else cycle_nodes))
    full_cycle = symmetric and (segmented or tracking_data is None)
    plotted_q = q[:cycle_nodes] if full_cycle else np.asarray(meta.get("source_q", q[:source_nodes]))
    plot_nodes = len(plotted_q)
    reference_nodes = (plot_nodes + 1) // 2 if mirrored else plot_nodes
    if plot_nodes < 2 or (mirrored and plot_nodes % 2 != 1):
        raise ValueError("A tracked interval requires two nodes; a mirrored cycle requires an odd node count.")
    reference = np.full((reference_nodes, len(names)), np.nan)
    if tracking_data is not None:
        mapping = next(
            (
                (obj.get("args") or {}).get("angle_mapping")
                for obj in settings.get("objectives", []) or []
                if obj.get("name") == "track_angles"
            ),
            None,
        )
        measured = tracking_data.variables.loc[tracking_data.variables["type"] == "angle"].set_index("name")
        channels = tracking_data.resolve_angle_names(names, mapping)
        measured = measured.reindex(channels)["mean"].reset_index(drop=True).dropna()
        for index, samples in measured.items():
            values = np.asarray(samples, dtype=float)
            if len(values) == reference_nodes - 1:
                reference[:, index] = np.concatenate((values, values[-1:]))
            else:
                reference[:, index] = np.interp(
                    np.linspace(0, 1, reference_nodes), np.linspace(0, 1, len(values)), values
                )
    if mirrored:
        reference = expand_half_cycle(reference, names, negate)
    curves = {}
    for index, (name, kind) in enumerate(zip(names, _coordinate_kinds(model, names))):
        canonical_name = DEFAULT_ANGLE_ALIASES.get(name, name)
        sign = -1 if canonical_name in ("knee_angle", "knee_angle_r", "knee_angle_l") else 1
        scale = 1.0 if kind == "trans" else sign * 180.0 / np.pi
        curves[name] = {
            "title": name.replace("_", " ").capitalize(),
            "unit": "m" if kind == "trans" else "deg",
            "simulation": scale * plotted_q[:, index],
            "experimental": scale * reference[:, index],
        }
    duration = float(meta["dur"] if full_cycle else meta.get("source_dur", meta["dur"]))
    reference_duration = tracking_data.trial_duration if tracking_data is not None else None
    return {
        "x": np.linspace(
            0, (50.0 if half_reference and not symmetric else 100.0) if segmented else duration, plot_nodes
        ),
        "x_label": "Gait cycle (%)" if segmented else "Time (s)",
        "curves": curves,
        "selected": selected,
        "mirrored": mirrored,
        "time_normalized": bool(
            not segmented and reference_duration is not None and not np.isclose(reference_duration, duration)
        ),
    }


class _JointAnglePanel:
    """Display selectable model coordinate curves in a floating panel.

    Parameters
    ----------
    gui : viser.GuiApi
        GUI used to create the floating corner panel.
    data : dict
        Curves and their time or gait-cycle axis from ``prepare_joint_angles``.
    """

    def __init__(self, gui, data):
        self.data = data
        self._plots = []
        self.panel = gui.add_panel()
        self.panel.float(x=15, y=-15, width=370, height=min(750, 100 + 170 * len(data["selected"])))
        with self.panel.add_tab("Coordinates"):
            gui.add_html(
                '<span style="color:#2563eb">Simulation</span> · <span style="color:#d97706">Experimental</span>'
            )
            if data["mirrored"]:
                gui.add_markdown("Reference: measured half stride plus its mirrored half.")
            if data.get("time_normalized"):
                gui.add_markdown("Experimental timing is normalized to the simulated interval.")
            for index, name in enumerate(data["selected"]):
                selector = gui.add_dropdown(f"Plot {index + 1}", options=tuple(data["curves"]), initial_value=name)
                curve = data["curves"][name]
                plot = gui.add_uplot(
                    (data["x"], curve["simulation"], curve["experimental"]),
                    (
                        {},
                        {"label": "Simulation", "stroke": "#2563eb", "points": {"show": False}},
                        {"label": "Experimental", "stroke": "#d97706", "dash": [5, 3], "points": {"show": False}},
                    ),
                    title=curve["title"],
                    scales={"x": {"time": False, "range": (float(data["x"][0]), float(data["x"][-1]))}},
                    axes=({"label": data["x_label"], "size": 30}, {"label": curve["unit"], "size": 45}),
                    legend={"show": False},
                    cursor={"show": False},
                    height=120,
                )
                self._plots.append((selector, plot))
                selector.on_update(self._update)

    def _update(self, _event: object) -> None:
        """Update plot data, titles, and units after a coordinate selection.

        Parameters
        ----------
        _event : viser.GuiEvent
            Event emitted by a coordinate dropdown.
        """
        for selector, plot in self._plots:
            curve = self.data["curves"][selector.value]
            plot.title = curve["title"]
            plot.axes = ({"label": self.data["x_label"], "size": 30}, {"label": curve["unit"], "size": 45})
            plot.data = (self.data["x"], curve["simulation"], curve["experimental"])


class Viewer:
    """
    Browser viewer of a motion (viser server).

    Parameters
    ----------
    model : BiosymModel
    q : array-like
        Coordinates ``(frames, n_q)``.
    times : array-like
        Time of each frame in seconds.
    meshes : list of dict, optional
        From :func:`load_model_meshes`. Empty or None draws a stick figure.
    port : int
        Port of the web server.
    loop : bool
        Restart at the end of the motion.
    title : str
        Label of the control panel.
    muscles : list of dict, optional
        From :func:`muscle_paths`; drawn as lines through their path points.
    activation : array-like, optional
        Muscle activations ``(frames, len(muscles))`` in ``[0, 1]`` that colour the lines
        (grey-blue at 0, red at 1); without them the lines are uniform.
    wrench, wrench_bodies : array-like and list of str, optional
        Contact force and moment about the body origins ``(frames, bodies, 6)`` in body weights and the contact bodies
        (``meta["wrench"]`` of :func:`motion_from_solution`). With them one green arrow per foot shows the ground
        reaction force, from the centre of pressure (:func:`foot_forces`), hidden while the foot is unloaded.
    force_scale : float, optional
        Arrow length in metres per body weight. Default 0.4.
    joint_angles : dict, optional
        Complete simulated and experimental curves for one gait cycle or trial,
        as returned by :func:`prepare_joint_angles`.

    Notes
    -----
    Controls: play/pause, playback speed, frame slider, camera presets (side,
    front, top, iso), a lock-pelvis switch and switches for the contact spheres
    (blue; red while they penetrate the ground), the muscles and the force vectors; the camera can always be orbited
    with the mouse.
    """

    MUSCLE_REST = np.array([150.0, 160.0, 205.0])       # activation 0
    MUSCLE_ACTIVE = np.array([225.0, 35.0, 35.0])       # activation 1
    SPHERE_FREE = (70, 130, 220)       # contact sphere above the ground
    SPHERE_TOUCH = (230, 70, 60)       # sphere penetrating the ground
    FORCE_COLOR = (80, 215, 110)       # ground reaction force arrows
    FORCE_SCALE = 0.4                  # metres of arrow per body weight
    PRESETS = {"side": (0.0, 0.9, 3.5), "front": (3.5, 0.9, 0.0), "top": (0.0, 4.5, 0.01), "iso": (2.5, 1.6, 2.5)}

    def __init__(self, model, q, times, meshes=None, port=8080, loop=True, title="biosym",
                 muscles=None, activation=None, wrench=None, wrench_bodies=None, force_scale=0.4,
                 joint_angles=None):
        import viser

        self.times = np.asarray(times, dtype=float)
        self.names, self.R, self.p = body_poses(model, np.asarray(q, dtype=float))
        self.index = {n: i for i, n in enumerate(self.names)}
        self.loop = loop
        self.n = len(self.times)
        self.pelvis = self.index.get("pelvis", 0)

        self.server = viser.ViserServer(port=port)
        self.server.scene.set_up_direction("+y")
        self._cell = 0.5
        self._ground = self.server.scene.add_grid("/ground", width=6.0, height=6.0, cell_size=self._cell,
                                                  plane="xz", position=(0.0, 0.0, 0.0))
        self._shift = self._pelvis_drift()

        self._meshes = []
        for m in meshes or []:
            if m["body"] in self.index:
                h = self.server.scene.add_mesh_simple(
                    f"/model/{m['body']}/{m['name']}", vertices=m["vertices"], faces=m["faces"],
                    color=(214, 204, 184), flat_shading=False)
                self._meshes.append((h, self.index[m["body"]]))
        self._spheres = []
        for c in contact_spheres(model):
            if c["body"] in self.index:
                h = self.server.scene.add_icosphere(
                    f"/contact/{c['name']}", radius=c["radius"], color=self.SPHERE_FREE,
                    position=(0.0, 0.0, 0.0), subdivisions=2, opacity=0.55)
                self._spheres.append([h, self.index[c["body"]], c["pos"], c["radius"], False])
        self._muscle_bodies = self._muscle_local = self._muscle_ends = self._activation = None
        usable = [m for m in (muscles or []) if all(b in self.index for b in m["bodies"])]
        if usable:
            self._muscle_bodies = np.array([self.index[b] for m in usable for b in m["bodies"]])
            self._muscle_local = np.concatenate([m["points"] for m in usable])
            sizes = np.cumsum([0] + [len(m["points"]) for m in usable])
            # point pairs (a, a + 1) of every muscle, none across two muscles
            self._muscle_ends = np.array([(i, i + 1) for k in range(len(usable))
                                          for i in range(sizes[k], sizes[k + 1] - 1)])
            self._segment_muscle = np.array([k for k in range(len(usable)) for _ in range(sizes[k + 1] - sizes[k] - 1)])
            act = None if activation is None else np.asarray(activation, float)
            if act is not None and act.shape[1] == len(muscles):
                kept = {id(m) for m in usable}
                keep = [i for i, m in enumerate(muscles) if id(m) in kept]
                act = act[:, keep]
            else:
                act = None
            self._activation = act
            self._n_muscles = len(usable)
            self._muscle_handle = self.server.scene.add_line_segments(
                "/muscles", points=np.zeros((len(self._muscle_ends), 2, 3), np.float32),
                colors=(150, 160, 205), thickness=2.0, thickness_units="screen")
        self._feet = None
        self.force_scale = float(force_scale)
        if wrench is not None and wrench_bodies is not None and all(b in self.index for b in wrench_bodies) \
                and len(wrench) == self.n:
            self._feet = foot_forces(wrench, self.p[:, [self.index[b] for b in wrench_bodies]], list(wrench_bodies))
            self._force_handle = None
        self._bones = None
        if not self._meshes:
            from biosym.results.data import _body_parents

            parents = _body_parents(model)
            self._bones = [(self.index[c], self.index[u]) for c, u in parents.items()
                           if c in self.index and u in self.index]

        with self.server.gui.add_folder(title):
            self.play = self.server.gui.add_checkbox("Play", True)
            self.speed = self.server.gui.add_slider("Speed", min=0.05, max=2.0, step=0.05, initial_value=1.0)
            self.frame = self.server.gui.add_slider("Frame", min=0, max=max(self.n - 1, 1), step=1, initial_value=0)
            self.lock = self.server.gui.add_checkbox("Lock pelvis", True)
            self.show_spheres = self.server.gui.add_checkbox("Contact spheres", True)
            self.show_muscles = self.server.gui.add_checkbox("Muscles", self._muscle_ends is not None)
            # Activation that is drawn fully red. Effort-optimal solutions activate many muscles a little (median of a
            # few percent), which a fixed 0-1 scale shows as grey; the default is the solution's largest activation.
            peak = 1.0 if self._activation is None else float(np.max(self._activation))
            self.muscle_scale = self.server.gui.add_slider(
                "Activation for red", min=0.01, max=1.0, step=0.01,
                initial_value=float(np.clip(np.ceil(peak * 100) / 100, 0.01, 1.0)))
            self.show_forces = self.server.gui.add_checkbox("Force vectors", self._feet is not None)
            self._camera = self.server.gui.add_button_group("Camera", tuple(self.PRESETS))

        @self._camera.on_click
        def _(_event):
            for client in self.server.get_clients().values():
                self._aim(client, self._camera.value)

        self._joint_angles = _JointAnglePanel(self.server.gui, joint_angles) if joint_angles is not None else None
        self.show(0)

    def _pelvis_drift(self):
        """Horizontal pelvis travel taken out when it is locked, ``(frames, 3)``; see :func:`pelvis_drift`."""
        return pelvis_drift(self.p[:, self.pelvis])

    def _target(self):
        return np.array([0.0, 0.9, 0.0])

    def _aim(self, client, name):
        target = self._target()
        client.camera.position = np.asarray(self.PRESETS[name]) + np.array([target[0], 0.0, target[2]])
        client.camera.look_at = tuple(target)

    def show(self, k):
        """Display frame ``k``."""
        d = self._shift[k] if self.lock.value else np.zeros(3)
        self._ground.position = (-d[0] % self._cell, 0.0, -d[2] % self._cell)    # the floor moves with the model
        for h, bi in self._meshes:
            h.wxyz = _quat(self.R[k, bi])
            h.position = self.p[k, bi] - d
        for sphere in self._spheres:
            h, bi, local, radius, touching = sphere
            h.visible = bool(self.show_spheres.value)
            centre = self.p[k, bi] + self.R[k, bi] @ local - d
            h.position = centre
            touch = bool(centre[1] < radius)
            if touch != touching:
                h.color = self.SPHERE_TOUCH if touch else self.SPHERE_FREE
                sphere[4] = touch
        if self._muscle_ends is not None:
            self._muscle_handle.visible = bool(self.show_muscles.value)
            if self.show_muscles.value:
                body = self._muscle_bodies
                world = self.p[k, body] + np.einsum("nij,nj->ni", self.R[k, body], self._muscle_local) - d
                a = np.full(self._n_muscles, 0.5) if self._activation is None else \
                    np.clip(self._activation[k] / max(float(self.muscle_scale.value), 1e-6), 0.0, 1.0)
                rgb =(1.0 - a[:, None]) * self.MUSCLE_REST + a[:, None] * self.MUSCLE_ACTIVE
                self._muscle_handle.points = world[self._muscle_ends].astype(np.float32)
                self._muscle_handle.colors = np.repeat(rgb[self._segment_muscle][:, None, :], 2, axis=1).astype(np.uint8)
        if self._feet is not None:
            self._show_forces(k, d)
        if self._bones:
            seg = np.array([[self.p[k, a] - d, self.p[k, b] - d] for a, b in self._bones], dtype=np.float32)
            self.server.scene.add_line_segments("/stick", points=seg, colors=(60, 60, 60), thickness=3.0, thickness_units="screen")

    def _show_forces(self, k, d):
        """Draw the foot force arrows of frame ``k`` (one mesh, replaced under the same name; hidden when unloaded)."""
        feet = self._feet
        on = bool(self.show_forces.value) and bool(feet["visible"][k].any())
        if not on:
            if self._force_handle is not None:
                self._force_handle.visible = False
            return
        vec = feet["force"][k] * self.force_scale * feet["visible"][k][:, None]
        vertices, faces = arrow_mesh(feet["origin"][k] - d, vec)
        self._force_handle = self.server.scene.add_mesh_simple(
            "/forces", vertices=vertices.astype(np.float32), faces=faces.astype(np.uint32), color=self.FORCE_COLOR,
            side="double", flat_shading=False)

    def serve(self):
        """Run the playback loop until interrupted."""
        last, k = time.perf_counter(), 0.0
        dt_frame = max(float(np.median(np.diff(self.times))) if self.n > 1 else 1.0, 1e-6)
        while True:
            now = time.perf_counter()
            dt, last = now - last, now
            if self.play.value and self.n > 1:
                k += dt * self.speed.value / dt_frame
                if k >= self.n - 1:
                    k = 0.0 if self.loop else float(self.n - 1)
                self.frame.value = int(k)
            else:
                k = float(self.frame.value)
            self.show(int(self.frame.value))
            time.sleep(1 / 30)

    def close(self):
        """Stop the web server."""
        self.server.stop()


def save_still(model, q, path, meshes=None, frame=0, views=("side", "front", "top"), dpi=110):
    """
    Write a still image of one frame from several viewpoints (no browser needed).

    Parameters
    ----------
    model : BiosymModel
    q : array-like
        Coordinates ``(frames, n_q)`` or one frame ``(n_q,)``.
    path : str or Path
        PNG file to write.
    meshes : list of dict, optional
        From :func:`load_model_meshes`; without them the model is drawn as a stick
        figure.
    frame : int
        Frame to draw.
    views : tuple of str
        Any of ``"side"`` (x forward, y up), ``"front"`` (z, y up) and ``"top"``
        (x, z).
    dpi : int

    Returns
    -------
    Path
        The file written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = np.atleast_2d(np.asarray(q, dtype=float))
    names, R, p = body_poses(model, q[frame:frame + 1])
    index = {n: i for i, n in enumerate(names)}
    axes_of = {"side": (0, 1), "front": (2, 1), "top": (0, 2)}
    fig, axs = plt.subplots(1, len(views), figsize=(4.2 * len(views), 6.0), squeeze=False)
    parents = None
    if not meshes:
        from biosym.results.data import _body_parents

        parents = _body_parents(model)
    for ax, view in zip(axs[0], views):
        a, b = axes_of[view]
        if meshes:
            for m in meshes:
                if m["body"] in index:
                    i = index[m["body"]]
                    w = m["vertices"].astype(float) @ R[0, i].T + p[0, i]
                    ax.plot(w[::3, a], w[::3, b], ".", ms=0.6, color="0.3")
        else:
            for child, parent in parents.items():
                if child in index and parent in index:
                    ax.plot([p[0, index[parent], a], p[0, index[child], a]],
                            [p[0, index[parent], b], p[0, index[child], b]], "-", color="0.3")
        if view != "top":
            ax.axhline(0.0, color="g", lw=0.6)
        ax.set_aspect("equal")
        ax.set_title(view)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return Path(path)


def model_geometry(model, geometry_dir=None):
    """
    Meshes and muscle lines of a model: from its visuals file when the model yaml names one, else from its OpenSim file.

    Parameters
    ----------
    model : BiosymModel
    geometry_dir : str or Path, optional
        Mesh folder of an OpenSim model; found next to the model when omitted.

    Returns
    -------
        ``(meshes, muscles)``; empty meshes give the stick figure, ``muscles`` None when there are none.
    """
    visuals = getattr(model, "visuals_file", None)
    if visuals:
        return load_model_visuals(visuals)
    osim = getattr(model, "osim_file", None)
    folder = find_geometry_dir(osim, geometry_dir)
    meshes = load_model_meshes(osim, folder) if folder is not None and osim else []
    return meshes, (muscle_paths(osim) if osim else None)


def view_solution(model, solution, cycles=3, geometry_dir=None, port=8080, block=True, title="biosym",
                  settings=None, open_browser=True, force_vectors=True, force_scale=0.4,
                  tracking_data=None, joint_angles=True):
    """
    Open the viewer on a solved problem.

    Parameters
    ----------
    model : BiosymModel
    solution : Solution or tuple or str or Path
        See :func:`motion_from_solution`.
    cycles : int
        Periodic cycles to play.
    geometry_dir : str or Path, optional
        Mesh folder; found automatically next to the model when omitted, with a
        stick-figure fallback.
    port : int
    block : bool
        Run the playback loop (until Ctrl+C) instead of returning the viewer.
    title : str
    settings : dict, optional
        The problem settings saved with the result; a half-cycle problem is expanded to the full cycle.
    open_browser : bool, optional
        Open the viewer's page in the default browser, as the optimisation dashboard does. Default True.
    force_vectors : bool, optional
        Draw the ground reaction force of each foot as an arrow when the model has an implicit contact law (a switch in
        the panel); skipped silently otherwise. Default True.
    force_scale : float, optional
        Arrow length in metres per body weight. Default 0.4.
    tracking_data : TrackingData, optional
        Processed measurements shared with a tracking problem. Saved solutions
        load the reference from ``settings.tracking_data`` when omitted.
    joint_angles : bool or str or sequence of str, optional
        True initially plots hip, knee, and ankle coordinates. A coordinate name
        or sequence selects other initial plots. Every plot offers all model
        coordinates and overlays matching IK measurements. False hides the panel.

    Returns
    -------
    Viewer
        The viewer when ``block`` is False.
    """
    if isinstance(solution, (str, Path)):
        with open(solution, "rb") as stream:
            saved = pickle.load(stream)
        solution = saved[0]
        if settings is None:
            settings = saved[2]
    q, t, meta = motion_from_solution(solution, model, cycles, settings)
    meshes, muscles = model_geometry(model, geometry_dir)
    comparisons = None
    if joint_angles:
        config = (settings or {}).get("tracking_data")
        if tracking_data is None and config and config.get("ik_file") is not None:
            try:
                tracking_data = TrackingData.from_config(**dict(config)).preprocess(settings["nnodes"])
            except (OSError, ValueError) as exc:
                print(f"Joint-angle reference unavailable ({exc}); showing simulated coordinates.")
        comparisons = prepare_joint_angles(
            model, q, meta, settings, tracking_data, coordinates=None if joint_angles is True else joint_angles
        )
    viewer = Viewer(model, q, t, meshes, port=port, title=title, muscles=muscles,
                    activation=meta.get("activation"),
                    wrench=meta.get("wrench") if force_vectors else None, wrench_bodies=meta.get("wrench_bodies"),
                    force_scale=force_scale, joint_angles=comparisons)
    print(f"Viewer at http://localhost:{port}" + ("" if meshes else "  (no geometry found: stick figure)"))
    if open_browser:
        import webbrowser
        try:
            webbrowser.open(f"http://localhost:{port}")
        except Exception as exc:  # no browser available (e.g. a remote shell)
            print(f"   Could not open a browser ({exc}); open the URL above manually.")
    if not block:
        return viewer
    try:
        viewer.serve()
    except KeyboardInterrupt:
        viewer.close()
    return viewer


def main(argv=None):
    """Command line entry point: ``biosym-view RESULT.pkl``."""
    ap = argparse.ArgumentParser(prog="biosym-view", description="View a saved solution in the browser.")
    ap.add_argument("result", help="pickle written through settings.output.file")
    ap.add_argument("--model", help="model definition (default: the one saved with the result)")
    ap.add_argument("--geometry", help="folder with the .vtp meshes")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-browser", action="store_true", help="do not open the viewer in the browser")
    ap.add_argument("--no-force-vectors", action="store_true", help="do not draw the ground reaction force arrows")
    ap.add_argument("--no-joint-angles", action="store_true", help="hide simulated and experimental joint-angle plots")
    ap.add_argument("--joint-angles", nargs="+", metavar="COORDINATE", help="model coordinates to plot initially")
    ap.add_argument("--still", help="write a PNG of one frame instead of serving the viewer")
    ap.add_argument("--frame", type=int, default=0, help="frame of --still")
    args = ap.parse_args(argv)

    from biosym.model.model import BiosymModel

    with open(args.result, "rb") as f:
        saved = pickle.load(f)
    # the forward kinematics stays unbuilt (lazy): the viewer uses the numeric BodyKinematics
    model = BiosymModel(args.model or saved[2]["settings"]["model"], compile_eom=False, fit_muscle_paths=False)
    if args.still:
        q, _, _ = motion_from_solution(saved[0], model, args.cycles, saved[2])
        meshes, _ = model_geometry(model, args.geometry)
        print("wrote", save_still(model, q, args.still, meshes, args.frame))
        return
    view_solution(model, saved[0], cycles=args.cycles, geometry_dir=args.geometry,
                  port=args.port, title=Path(args.result).stem, settings=saved[2], open_browser=not args.no_browser,
                  force_vectors=not args.no_force_vectors,
                  joint_angles=False if args.no_joint_angles else (args.joint_angles or True))


if __name__ == "__main__":
    main()
