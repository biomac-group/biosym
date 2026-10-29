"""
Interactive 3D viewer for solved gait problems.

The geometry of an OpenSim model (``.vtp`` meshes referenced by its bodies) is
loaded once, expressed in the body frames, and moved every frame with the
model's own forward kinematics (:class:`BodyKinematics`). The browser does the
rendering (viser, three.js), so playback speed, orbiting and camera presets cost
nothing in Python.

Needs the optional dependency ``viser`` (``pip install biosym[viewer]``); the
mesh loading and the pose computation need only numpy and jax.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from biosym.utils import useful_functions as uf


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
        Model file; each ``Body`` lists ``DisplayGeometry`` entries with a
        ``geometry_file``, ``transform`` (three body-fixed XYZ rotations in rad,
        then three translations) and ``scale_factors``.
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
    for body in root.iter("Body"):
        vis = body.find("VisibleObject")
        if vis is None:
            continue
        body_scale = np.array((vis.findtext("scale_factors") or "1 1 1").split(), dtype=float)
        for dg in vis.iter("DisplayGeometry"):
            fname = (dg.findtext("geometry_file") or "").strip()
            if not fname or Path(fname).stem in skip:
                continue
            path = geometry_dir / fname
            if not path.exists():
                continue
            v, f = read_vtp(path)
            scale = np.array((dg.findtext("scale_factors") or "1 1 1").split(), dtype=float) * body_scale
            tr = np.array((dg.findtext("transform") or "0 0 0 0 0 0").split(), dtype=float)
            R = uf.rotation_matrix_xyz(tr[:3])
            v = (v * scale) @ np.asarray(R).T + tr[3:]
            meshes.append({"name": Path(fname).stem, "body": body.get("name"),
                           "vertices": v.astype(np.float32), "faces": f.astype(np.int32)})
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
# viewer
# ---------------------------------------------------------------------------
def _quat(R):
    from viser.transforms import SO3

    return SO3.from_matrix(R).wxyz


def view(model, q, times, meshes, grf=None, port=8080, loop=True, title="biosym"):
    """
    Serve an interactive viewer of a motion at ``http://localhost:<port>``.

    Parameters
    ----------
    model : BiosymModel
    q : array-like
        Coordinates ``(frames, n_q)``.
    times : array-like
        Time of each frame in seconds ``(frames,)``.
    meshes : list of dict
        From :func:`load_model_meshes`.
    grf : dict, optional
        ``{"origin": (frames, k, 3), "force": (frames, k, 3)}`` ground reaction
        arrows (force in N, origin in m); drawn as line segments.
    port : int
        Port of the web server.
    loop : bool
        Restart at the end of the motion.
    title : str
        Label shown in the control panel.

    Returns
    -------
    viser.ViserServer
        The running server. The call blocks until interrupted when used from a
        script via :func:`serve_forever`.
    """
    import viser

    q = np.asarray(q, dtype=float)
    times = np.asarray(times, dtype=float)
    names, R, p = body_poses(model, q)
    index = {n: i for i, n in enumerate(names)}
    nframes = len(q)

    server = viser.ViserServer(port=port)
    server.scene.set_up_direction("+y")
    server.scene.add_grid("/ground", width=6.0, height=6.0, plane="xz", position=(0.0, 0.0, 0.0))

    handles = []
    palette = (0.84, 0.80, 0.72)
    for m in meshes:
        if m["body"] not in index:
            continue
        h = server.scene.add_mesh_simple(
            f"/model/{m['body']}/{m['name']}", vertices=m["vertices"], faces=m["faces"],
            color=tuple(int(255 * c) for c in palette), flat_shading=False)
        handles.append((h, index[m["body"]]))

    def show(k):
        for h, bi in handles:
            h.wxyz = _quat(R[k, bi])
            h.position = p[k, bi]
        if grf is not None:
            seg = np.stack([grf["origin"][k], grf["origin"][k] + grf["force"][k] / 700.0], axis=1)
            server.scene.add_line_segments("/grf", points=seg, colors=(220, 40, 40), line_width=4.0)

    with server.gui.add_folder(title):
        play = server.gui.add_checkbox("Play", True)
        speed = server.gui.add_slider("Speed", min=0.05, max=2.0, step=0.05, initial_value=1.0)
        frame = server.gui.add_slider("Frame", min=0, max=max(nframes - 1, 1), step=1, initial_value=0)
        follow = server.gui.add_checkbox("Follow pelvis", False)
        view_btn = server.gui.add_button_group("Camera", ("side", "front", "top", "iso"))

    pelvis = index.get("pelvis", 0)
    presets = {"side": (0.0, 0.9, 3.5), "front": (3.5, 0.9, 0.0), "top": (0.0, 4.5, 0.01), "iso": (2.5, 1.6, 2.5)}

    def aim(client, name):
        target = p[int(frame.value), pelvis] if follow.value else np.array([0.0, 0.9, 0.0])
        client.camera.position = np.asarray(presets[name]) + np.array([target[0], 0.0, target[2]])
        client.camera.look_at = (target[0], 0.9, target[2])

    @view_btn.on_click
    def _(event):
        for client in server.get_clients().values():
            aim(client, view_btn.value)

    show(0)
    server._biosym_state = (play, speed, frame, follow, pelvis, p, times, loop, show)
    return server


def serve_forever(server):
    """Drive the playback loop of a server returned by :func:`view`."""
    play, speed, frame, follow, pelvis, p, times, loop, show = server._biosym_state
    n = len(times)
    last = time.perf_counter()
    k = 0.0
    while True:
        now = time.perf_counter()
        dt, last = now - last, now
        if play.value and n > 1:
            k += dt * speed.value / max(np.median(np.diff(times)), 1e-6)
            if k >= n - 1:
                k = 0.0 if loop else n - 1
            frame.value = int(k)
        else:
            k = float(frame.value)
        show(int(frame.value))
        if follow.value:
            for client in server.get_clients().values():
                t = p[int(frame.value), pelvis]
                client.camera.look_at = (t[0], 0.9, t[2])
        time.sleep(1 / 30)
