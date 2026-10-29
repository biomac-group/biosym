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


def motion_from_solution(solution, model, cycles=1):
    """
    Coordinates and times of a solution, tiled over several periodic cycles.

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

    Returns
    -------
    tuple
        Coordinates ``(frames, n_q)``, times ``(frames,)`` and a dict with
        ``dur``, ``speed`` and ``nnodes``.
    """
    if isinstance(solution, (str, Path)):
        with open(solution, "rb") as f:
            solution = pickle.load(f)[0]
    states, globals_ = (solution.states, solution.globals) if hasattr(solution, "states") else solution
    q = np.asarray(states.q, dtype=float)
    n = len(q)
    dur = float(np.ravel(globals_.dur)[0]) if globals_ is not None else float(n)
    speed = float(np.linalg.norm(np.ravel(globals_.speed))) if globals_ is not None else 0.0
    h = dur / max(n - 1, 1)
    tx = [c.removeprefix("q_") for c in model.coordinates.names].index("pelvis_tx")
    stride = q[-1, tx] - q[0, tx] if n > 1 else 0.0
    blocks = []
    for c in range(max(int(cycles), 1)):
        shift = np.zeros(q.shape[1])
        shift[tx] = stride * c
        blocks.append((q[:-1] if n > 1 else q) + shift)
    if n > 1:
        last = np.zeros(q.shape[1])
        last[tx] = stride * (len(blocks) - 1)
        blocks.append(q[-1:] + last)
    q_all = np.concatenate(blocks)
    return q_all, np.arange(len(q_all)) * h, {"dur": dur, "speed": speed, "nnodes": n}


# ---------------------------------------------------------------------------
# viewer
# ---------------------------------------------------------------------------
def _quat(R):
    from viser.transforms import SO3

    return SO3.from_matrix(R).wxyz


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

    Notes
    -----
    Controls: play/pause, playback speed, frame slider, camera presets (side,
    front, top, iso) and a follow-pelvis switch; the camera can always be orbited
    with the mouse.
    """

    PRESETS = {"side": (0.0, 0.9, 3.5), "front": (3.5, 0.9, 0.0), "top": (0.0, 4.5, 0.01), "iso": (2.5, 1.6, 2.5)}

    def __init__(self, model, q, times, meshes=None, port=8080, loop=True, title="biosym"):
        import viser

        self.times = np.asarray(times, dtype=float)
        self.names, self.R, self.p = body_poses(model, np.asarray(q, dtype=float))
        self.index = {n: i for i, n in enumerate(self.names)}
        self.loop = loop
        self.n = len(self.times)
        self.pelvis = self.index.get("pelvis", 0)

        self.server = viser.ViserServer(port=port)
        self.server.scene.set_up_direction("+y")
        self.server.scene.add_grid("/ground", width=6.0, height=6.0, plane="xz", position=(0.0, 0.0, 0.0))

        self._meshes = []
        for m in meshes or []:
            if m["body"] in self.index:
                h = self.server.scene.add_mesh_simple(
                    f"/model/{m['body']}/{m['name']}", vertices=m["vertices"], faces=m["faces"],
                    color=(214, 204, 184), flat_shading=False)
                self._meshes.append((h, self.index[m["body"]]))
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
            self.follow = self.server.gui.add_checkbox("Follow pelvis", False)
            self._camera = self.server.gui.add_button_group("Camera", tuple(self.PRESETS))

        @self._camera.on_click
        def _(_event):
            for client in self.server.get_clients().values():
                self._aim(client, self._camera.value)

        self.show(0)

    def _target(self):
        t = self.p[int(self.frame.value), self.pelvis] if self.follow.value else np.array([0.0, 0.9, 0.0])
        return np.array([t[0], 0.9, t[2]])

    def _aim(self, client, name):
        target = self._target()
        client.camera.position = np.asarray(self.PRESETS[name]) + np.array([target[0], 0.0, target[2]])
        client.camera.look_at = tuple(target)

    def show(self, k):
        """Display frame ``k``."""
        for h, bi in self._meshes:
            h.wxyz = _quat(self.R[k, bi])
            h.position = self.p[k, bi]
        if self._bones:
            seg = np.array([[self.p[k, a], self.p[k, b]] for a, b in self._bones], dtype=np.float32)
            self.server.scene.add_line_segments("/stick", points=seg, colors=(60, 60, 60), thickness=3.0, thickness_units="screen")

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
            if self.follow.value:
                for client in self.server.get_clients().values():
                    client.camera.look_at = tuple(self._target())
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


def view_solution(model, solution, cycles=3, geometry_dir=None, port=8080, block=True, title="biosym"):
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

    Returns
    -------
    Viewer
        The viewer when ``block`` is False.
    """
    q, t, _ = motion_from_solution(solution, model, cycles)
    folder = find_geometry_dir(getattr(model, "osim_file", None), geometry_dir)
    meshes = load_model_meshes(model.osim_file, folder) if folder is not None and model.osim_file else []
    viewer = Viewer(model, q, t, meshes, port=port, title=title)
    print(f"Viewer at http://localhost:{port}" + ("" if meshes else "  (no geometry found: stick figure)"))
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
    ap.add_argument("--still", help="write a PNG of one frame instead of serving the viewer")
    ap.add_argument("--frame", type=int, default=0, help="frame of --still")
    args = ap.parse_args(argv)

    from biosym.model.model import BiosymModel

    with open(args.result, "rb") as f:
        saved = pickle.load(f)
    model = BiosymModel(args.model or saved[2]["settings"]["model"], compile_eom=False)
    if args.still:
        q, _, _ = motion_from_solution(saved[0], model, args.cycles)
        folder = find_geometry_dir(getattr(model, "osim_file", None), args.geometry)
        meshes = load_model_meshes(model.osim_file, folder) if folder is not None and model.osim_file else []
        print("wrote", save_still(model, q, args.still, meshes, args.frame))
        return
    view_solution(model, saved[0], cycles=args.cycles, geometry_dir=args.geometry,
                  port=args.port, title=Path(args.result).stem)


if __name__ == "__main__":
    main()
