"""
Blender rendering of a solution: a video (or a still) of the model's meshes, optionally in dark mode.

``bpy`` (Blender as a Python module) is large, so it is an optional dependency: ``pip install biosym[render]``. The
module imports without it; :func:`render_video` and :func:`render_still` raise an ImportError that says how to get it.

The frame is OpenSim's (x forward, y up, z to the right of the model); Blender's is z up, which is a fixed rotation
applied to every pose, so the scene is built once and only the object transforms change per frame.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from biosym.results import viewer3d

# Background of the dark documentation theme (pydata-sphinx-theme, ``--pst-color-background``), so that a video
# embedded in the docs has no visible edge.
DOCS_DARK_BACKGROUND = "#14181e"
_BONE = (0.80, 0.82, 0.86)
_GRID = 0.02           # lightening of the floor tiles over the background

# Colours of the interactive viewer (``viewer3d.Viewer``), sRGB 0-255
MUSCLE_REST = np.array(viewer3d.Viewer.MUSCLE_REST)      # activation 0
MUSCLE_ACTIVE = np.array(viewer3d.Viewer.MUSCLE_ACTIVE)  # activation 1
SPHERE_FREE = viewer3d.Viewer.SPHERE_FREE                # contact sphere above the ground
SPHERE_TOUCH = viewer3d.Viewer.SPHERE_TOUCH              # contact sphere penetrating the ground
FORCE_COLOR = viewer3d.Viewer.FORCE_COLOR                # ground reaction force arrows

# OpenSim (x forward, y up, z right) -> Blender (x forward, y left, z up)
_C = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _bpy():
    try:
        import bpy
    except ImportError as exc:
        raise ImportError(
            "Rendering needs Blender's Python module. Install it with `pip install biosym[render]` (about 400 MB)."
        ) from exc
    return bpy


def _hex_to_linear(color):
    """Linear RGB of a hex string or an sRGB tuple in [0, 1]."""
    if isinstance(color, str):
        c = color.lstrip("#")
        rgb = [int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    else:
        rgb = [float(v) for v in color[:3]]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb)


def activation_colors(activation):
    """
    Colour of muscles by activation, the map of the interactive viewer.

    Parameters
    ----------
    activation : array-like
        Activations in [0, 1], any shape (values outside are clipped).

    Returns
    -------
        sRGB colours in [0, 1], shape ``activation.shape + (3,)``, linear in activation from the viewer's
        ``MUSCLE_REST`` (blue-grey) to ``MUSCLE_ACTIVE`` (red).
    """
    a = np.clip(np.asarray(activation, dtype=float), 0.0, 1.0)[..., None]
    return ((1.0 - a) * MUSCLE_REST + a * MUSCLE_ACTIVE) / 255.0


def sphere_touching(centres, radii):
    """
    Which contact spheres penetrate the ground, as the viewer decides it (centre height below the radius).

    Parameters
    ----------
    centres : numpy.ndarray
        Sphere centres ``(..., 3)`` in the OpenSim frame (y up, ground at y = 0).
    radii : numpy.ndarray
        Sphere radii, broadcastable to ``centres[..., 1]``.

    Returns
    -------
        Boolean array, True where the sphere is in contact.
    """
    return np.asarray(centres, dtype=float)[..., 1] < np.asarray(radii, dtype=float)


def tube_vertices(segments, radius, sides=6):
    """
    Vertices of thin prisms along line segments, for muscles drawn as one mesh with fixed topology.

    Parameters
    ----------
    segments : numpy.ndarray
        Segment end points ``(n, 2, 3)``.
    radius : float
        Radius of the tubes.
    sides : int, optional
        Corners of the cross-section. Default 6.

    Returns
    -------
        Vertices ``(n * 2 * sides, 3)``; the first ``sides`` of a segment are the ring at its start, the next ``sides``
        the ring at its end. Degenerate (zero-length) segments collapse to points.
    """
    seg = np.asarray(segments, dtype=float)
    d = seg[:, 1] - seg[:, 0]
    length = np.linalg.norm(d, axis=1, keepdims=True)
    d = d / np.maximum(length, 1e-12)
    ref = np.where(np.abs(d[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    u = np.cross(d, ref)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    v = np.cross(d, u)
    ang = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ring = radius * (np.cos(ang)[None, :, None] * u[:, None, :] + np.sin(ang)[None, :, None] * v[:, None, :])
    ring = ring * (length > 1e-9)[:, None, :]
    out = np.stack([seg[:, 0, None, :] + ring, seg[:, 1, None, :] + ring], axis=1)      # (n, 2, sides, 3)
    return out.reshape(-1, 3)


def tube_faces(n, sides=6):
    """Quad faces ``(n * sides, 4)`` joining the two rings of each prism from `tube_vertices`."""
    k = np.arange(sides)
    quad = np.stack([k, (k + 1) % sides, sides + (k + 1) % sides, sides + k], axis=1)
    base = (np.arange(n) * 2 * sides)[:, None, None]
    return (base + quad[None]).reshape(-1, 4)


def resample(q, t, fps, slowdown=1.0):
    """
    Resample a motion to a fixed frame rate.

    Parameters
    ----------
    q : numpy.ndarray
        Coordinates ``(frames, n_q)``.
    t : numpy.ndarray
        Times ``(frames,)`` of the rows of ``q``.
    fps : float
        Frames per second of the video.
    slowdown : float, optional
        Playback time per unit of motion time; 2 plays the motion at half speed. Default 1.

    Returns
    -------
        Coordinates ``(n_frames, n_q)``, linearly interpolated in time.
    """
    n = max(int(round((t[-1] - t[0]) * slowdown * fps)) + 1, 2)
    tt = np.linspace(t[0], t[-1], n)
    return np.stack([np.interp(tt, t, q[:, j]) for j in range(q.shape[1])], axis=1)


def _clear(bpy):
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _principled(mat):
    """The Principled BSDF node of a material (its name differs between Blender versions and locales)."""
    return next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def _material(bpy, name, color, roughness=0.5, metallic=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = _principled(mat)
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def _floor(bpy, background, tile=1.0, extent=60.0, fade=(2.5, 11.0)):
    """
    A floor of faintly different tiles that dissolves into the background with distance.

    The checker is evaluated in world coordinates, the fade from the plane's centre, so the plane can follow the
    camera while the tiles stay where they are.
    """
    bg = np.array(_hex_to_linear(background))
    mat = bpy.data.materials.new("floor")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    for n in list(nodes):
        nodes.remove(n)
    out = nodes.new("ShaderNodeOutputMaterial")
    geo = nodes.new("ShaderNodeNewGeometry")
    chk = nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 1.0 / tile
    chk.inputs["Color1"].default_value = (*(bg + _GRID * (1.0 - bg)), 1.0)
    chk.inputs["Color2"].default_value = (*(bg + 0.35 * _GRID * (1.0 - bg)), 1.0)
    links.new(geo.outputs["Position"], chk.inputs["Vector"])
    diffuse = nodes.new("ShaderNodeBsdfPrincipled")
    diffuse.inputs["Roughness"].default_value = 0.85
    diffuse.inputs["Specular IOR Level"].default_value = 0.1
    links.new(chk.outputs["Color"], diffuse.inputs["Base Color"])
    horizon = nodes.new("ShaderNodeEmission")
    horizon.inputs["Color"].default_value = (*bg, 1.0)
    # distance from the plane's centre -> 0 (tiles) ... 1 (background)
    coord = nodes.new("ShaderNodeTexCoord")
    length = nodes.new("ShaderNodeVectorMath")
    length.operation = "LENGTH"
    links.new(coord.outputs["Object"], length.inputs[0])
    ramp = nodes.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value = fade[0]
    ramp.inputs["From Max"].default_value = fade[1]
    ramp.clamp = True
    links.new(length.outputs["Value"], ramp.inputs["Value"])
    mix = nodes.new("ShaderNodeMixShader")
    links.new(ramp.outputs["Result"], mix.inputs["Fac"])
    links.new(diffuse.outputs["BSDF"], mix.inputs[1])
    links.new(horizon.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    bpy.ops.mesh.primitive_plane_add(size=extent, location=(0.0, 0.0, 0.0))
    plane = bpy.context.object
    plane.name = "floor"
    plane.data.materials.append(mat)
    return plane


def _sun(bpy, scene, name, energy, euler_deg, angle_deg=4.0, color=(1.0, 1.0, 1.0)):
    light = bpy.data.lights.new(name, "SUN")
    light.energy = energy
    light.angle = np.radians(angle_deg)
    light.color = color
    ob = bpy.data.objects.new(name, light)
    ob.rotation_euler = tuple(np.radians(euler_deg))
    scene.collection.objects.link(ob)
    return ob


def _translucent(mat, alpha):
    """Alpha-blended material (attribute names differ between Blender versions)."""
    _principled(mat).inputs["Alpha"].default_value = alpha
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "BLEND"
        except (TypeError, AttributeError):
            pass
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False
    if hasattr(mat, "show_transparent_back"):
        mat.show_transparent_back = False


def _muscle_object(bpy, scene, n_segments, sides, alpha):
    """One mesh for all muscles (fixed topology, point colours), so a frame only rewrites arrays."""
    faces = tube_faces(n_segments, sides)
    me = bpy.data.meshes.new("muscles")
    me.from_pydata(np.zeros((n_segments * 2 * sides, 3)).tolist(), [], faces.tolist())
    for p in me.polygons:
        p.use_smooth = True
    me.color_attributes.new("act", "FLOAT_COLOR", "POINT")
    mat = bpy.data.materials.new("muscles")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    attr = nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "act"
    bsdf = _principled(mat)
    bsdf.inputs["Roughness"].default_value = 0.45
    links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    _translucent(mat, alpha)
    me.materials.append(mat)
    ob = bpy.data.objects.new("muscles", me)
    scene.collection.objects.link(ob)
    return ob


def _force_object(bpy, scene, n_arrows, sides, color):
    """One mesh for all force arrows (fixed topology), so a frame only rewrites the vertices."""
    _, faces = viewer3d.arrow_mesh(np.zeros((n_arrows, 3)), np.ones((n_arrows, 3)), sides=sides)
    me = bpy.data.meshes.new("forces")
    me.from_pydata(np.zeros((n_arrows * (3 * sides + 1), 3)).tolist(), [], faces.tolist())
    for q in me.polygons:
        q.use_smooth = True
    mat = _material(bpy, "forces", _hex_to_linear(tuple(c / 255.0 for c in color)), roughness=0.35)
    bsdf = _principled(mat)
    for key in ("Emission Color", "Emission"):                      # glows a little, so the arrow reads inside the body
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = (*_hex_to_linear(tuple(c / 255.0 for c in color)), 1.0)
            break
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 0.8
    me.materials.append(mat)
    ob = bpy.data.objects.new("forces", me)
    scene.collection.objects.link(ob)
    return ob


def _build_scene(bpy, meshes, spheres, background, size, samples, body_color, sphere_color=None, sphere_alpha=0.55):
    """Create render settings, world, lights, floor and one Blender object per mesh; returns scene, camera, floor, objects."""
    _clear(bpy)
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine = next(e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES") if e in engines)
    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = samples
        for flag in ("use_shadows", "use_raytracing"):          # soft shadows; ray tracing is slow and unneeded
            if hasattr(scene.eevee, flag):
                setattr(scene.eevee, flag, flag == "use_shadows")
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = False

    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (*_hex_to_linear(background), 1.0)
    bg.inputs["Strength"].default_value = 1.0

    # key from the front-left and above, a cool rim from behind, a weak fill
    _sun(bpy, scene, "key", 3.0, (50, 0, 150), angle_deg=6.0, color=(1.0, 0.96, 0.9))
    _sun(bpy, scene, "rim", 2.2, (115, 0, -40), angle_deg=3.0, color=(0.75, 0.85, 1.0))
    _sun(bpy, scene, "fill", 0.7, (65, 0, 60), angle_deg=20.0)

    floor = _floor(bpy, background)
    mat = _material(bpy, "body", body_color)
    objects = {}
    for m in meshes:
        v = np.asarray(m["vertices"], dtype=float) @ _C.T
        me = bpy.data.meshes.new(m["name"])
        me.from_pydata(v.tolist(), [], np.asarray(m["faces"]).tolist())
        me.update()
        for p in me.polygons:
            p.use_smooth = True
        ob = bpy.data.objects.new(m["name"], me)
        ob.data.materials.append(mat)
        scene.collection.objects.link(ob)
        objects.setdefault(m["body"], []).append(ob)
    if spheres:
        smats = []
        for nm, col in (("free", SPHERE_FREE), ("touch", SPHERE_TOUCH)):
            smats.append(_material(bpy, f"sphere_{nm}", _hex_to_linear(tuple(c / 255.0 for c in col)), roughness=0.4))
            _translucent(smats[-1], sphere_alpha)
        for si, sp in enumerate(spheres):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=sp["radius"], segments=24, ring_count=12)
            ob = bpy.context.object
            ob.name = f"contact_{sp['name']}"
            ob.data.transform(_translation((_C @ np.asarray(sp["pos"], float)).tolist()))
            ob.data.materials.append(smats[0])
            ob["sphere_index"] = si
            for q in ob.data.polygons:
                q.use_smooth = True
            objects.setdefault(sp["body"], []).append(ob)
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    return scene, cam, floor, objects


def _translation(v):
    from mathutils import Matrix

    return Matrix.Translation(v)


def _pose(ob, R, p):
    """Place an object (mesh in the body frame, already in Blender axes) at the body pose (OpenSim frame)."""
    from mathutils import Matrix, Vector

    Rb = _C @ np.asarray(R, dtype=float) @ _C.T
    ob.matrix_world = Matrix.Translation(Vector(_C @ np.asarray(p, dtype=float))) @ Matrix(Rb.tolist()).to_4x4()


def _aim(cam, eye, target):
    from mathutils import Vector

    direction = Vector(target) - Vector(eye)
    cam.location = Vector(eye)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def smooth_follow(points, fps, window=1.0):
    """
    Smooth a followed trajectory so the stride oscillation does not shake the camera.

    Parameters
    ----------
    points : numpy.ndarray
        Positions ``(3, frames)``.
    fps : float
        Frames per second.
    window : float, optional
        Length of the moving average in seconds. Default 1.

    Returns
    -------
        Smoothed positions ``(3, frames)``. The linear trend is kept exactly, so a steady run is followed without lag
        and the ends are not pulled towards the middle.
    """
    pts = np.asarray(points, dtype=float)
    n = pts.shape[1]
    k = max(int(round(window * fps)), 1)
    if n < 3 or k < 3:
        return pts.copy()
    k = min(k, n)
    s = np.linspace(0.0, 1.0, n)
    out = np.empty_like(pts)
    for j in range(3):
        trend = pts[j, 0] + (pts[j, -1] - pts[j, 0]) * s
        res = pts[j] - trend
        padded = np.pad(res, k, mode="edge")
        out[j] = trend + np.convolve(padded, np.ones(k) / k, mode="same")[k:-k]
    return out


CAMERAS = {            # offset from the followed point (m, Blender axes: x forward, y left, z up), looking at it
    "side": (0.0, -4.6, 0.3),
    "three_quarter": (2.8, -3.6, 0.45),
    "front": (4.4, 0.0, 0.35),
}


def prepare_motion(model, solution, cycles=3, geometry_dir=None, settings=None, fps=30, slowdown=1.0):
    """
    Everything a render needs from a model and a solution, computed once.

    Parameters
    ----------
    model : BiosymModel
        Built model (``compile_eom=False`` suffices) with mesh geometry: an ``.osim`` file with its Geometry folder,
        or a visuals file (``additional_parameters.visuals``, `viewer3d.load_model_visuals`).
    solution : Solution or tuple or str or Path
        See `viewer3d.motion_from_solution`. A pickle written by a solve also provides ``settings``.
    cycles : int, optional
        Periodic cycles to play. Default 3.
    geometry_dir : str or Path, optional
        Mesh folder, found next to the model when omitted.
    settings : dict, optional
        The problem settings saved with the result; read from the pickle when omitted.
    fps : float, optional
        Frames per second of the later video. Default 30.
    slowdown : float, optional
        Playback time per unit of motion time (2 is half speed). Default 1.

    Returns
    -------
        A dict with the meshes, contact spheres, muscle paths and their activation per frame (empty when the solution
        has none), ``feet`` (centre of pressure, ground reaction force in body weights and visibility per foot and
        frame, see `viewer3d.foot_forces`; None without an implicit contact law), body names, rotations ``R`` and origins ``p`` per frame, and ``fps``;
        pass it to `render_motion`, as often as needed.
    """
    meshes, model_muscles = viewer3d.model_geometry(model, geometry_dir)
    if not meshes:
        raise ValueError("Rendering needs mesh geometry: an .osim file with its Geometry folder, or a visuals file "
                         "(additional_parameters.visuals in the model yaml).")
    if isinstance(solution, (str, Path)):
        import pickle

        with open(solution, "rb") as f:
            saved = pickle.load(f)
        solution = saved[0]
        if settings is None and len(saved) > 2:
            settings = saved[2]
    q, t, meta = viewer3d.motion_from_solution(solution, model, cycles, settings)
    names, R, p = viewer3d.body_poses(model, resample(q, t, fps, slowdown))
    muscles, activation = [], None
    if meta.get("activation") is not None:
        muscles = model_muscles or []
        if [m["name"] for m in muscles] == list(meta["muscle_names"]):
            activation = resample(meta["activation"], t, fps, slowdown)
        else:
            muscles = []
    feet = None
    if meta.get("wrench") is not None and all(b in names for b in meta["wrench_bodies"]):
        # the contact states are given per node of the solution; interpolate them like the coordinates
        w = meta["wrench"]
        w = resample(w.reshape(len(w), -1), t, fps, slowdown).reshape(-1, *w.shape[1:])
        feet = viewer3d.foot_forces(w, p[:, [names.index(b) for b in meta["wrench_bodies"]]], meta["wrench_bodies"])
    return {"meshes": meshes, "spheres": viewer3d.contact_spheres(model),
            "muscles": muscles, "activation": activation, "feet": feet,
            "names": names, "R": R, "p": p, "fps": fps, "dur": meta["dur"], "speed": meta["speed"]}


def render_motion(motion, path, size=(1920, 1080), background=DOCS_DARK_BACKGROUND, body_color=_BONE,
                  camera="three_quarter", focal_length=38.0, samples=24, contact_spheres=False,
                  muscles=False, muscle_radius=0.010, muscle_alpha=0.8, sphere_alpha=0.5, activation_max=None,
                  force_vectors=True, force_scale=0.4, frames_dir=None, still_frame=None, formats=("mp4",), poster=None):
    """
    Render a prepared motion (`prepare_motion`) to a video, or one frame to a PNG, with Blender.

    The camera follows the pelvis, so the runner stays in the picture while the floor moves past.

    Parameters
    ----------
    motion : dict
        From `prepare_motion`.
    path : str or Path
        Output file: ``.mp4`` (H.264) for a video, ``.png`` with ``still_frame``.
    size : tuple of int, optional
        Width and height in pixels. Default (1920, 1080).
    background : str or tuple, optional
        Hex string or sRGB tuple. Default `DOCS_DARK_BACKGROUND`, the dark theme of the documentation.
    body_color : tuple, optional
        sRGB colour of the bodies. Default a light bone grey.
    camera : {"side", "three_quarter", "front"} or tuple, optional
        Offset of the camera from the pelvis in Blender axes (x forward, y left, z up). Default "three_quarter".
    focal_length : float, optional
        Lens in mm. Default 38.
    samples : int, optional
        Render samples (EEVEE). Default 24.
    contact_spheres : bool, optional
        Also draw the model's contact spheres, translucent and, as in the interactive viewer, blue while above the
        ground and red while penetrating it. Default False.
    muscles : bool, optional
        Also draw the muscles as thin translucent tubes through their path points, coloured by activation as in the
        interactive viewer (needs ``motion["muscles"]``). One mesh is updated per frame. Default False.
    muscle_radius : float, optional
        Radius of the muscle tubes in metres. Default 0.010.
    activation_max : float, optional
        Activation drawn fully red (the scale of the colour map). Default: the largest activation of the motion, since
        effort-optimal gaits activate most muscles only a few percent, which a fixed 0-1 scale shows as grey.
    muscle_alpha, sphere_alpha : float, optional
        Opacity of the muscles and of the contact spheres.
    force_vectors : bool, optional
        Draw the ground reaction force of each foot as a green arrow (thin shaft, cone head) from its centre of pressure,
        pointing along the force, hidden while the foot is unloaded (below 0.02 body weights). Needs
        ``motion["feet"]``, which `prepare_motion` makes for models with an implicit contact law; skipped silently
        otherwise. Default True.
    force_scale : float, optional
        Arrow length in metres per body weight. Default 0.4.
    frames_dir : str or Path, optional
        Keep the frame PNGs here; they are written to a temporary folder and deleted otherwise.
    formats : tuple of str, optional
        Video files to write next to ``path`` (same stem) from the one set of frames: ``"mp4"`` (H.264) and/or
        ``"webm"`` (VP9, which also plays in browsers and previews without H.264). Default ``("mp4",)``.
    poster : float, optional
        Also write one of the video's frames, at this position in the clip (0 to 1), as ``<stem>.png``.
    still_frame : int, optional
        Render only this frame to ``path`` as a PNG instead of a video; negative counts from the end.

    Returns
    -------
        The path written.
    """
    bpy = _bpy()
    names, R, p, fps = motion["names"], motion["R"], motion["p"], motion["fps"]
    n = len(R)
    pelvis = names.index("pelvis") if "pelvis" in names else 0
    spheres = motion["spheres"] if contact_spheres else []
    scene, cam, floor, objects = _build_scene(bpy, motion["meshes"], spheres, background, size, samples, body_color,
                                              sphere_alpha=sphere_alpha)
    sph_obs = [ob for objs in objects.values() for ob in objs if "sphere_index" in ob.keys()]
    sph_mats = [bpy.data.materials["sphere_free"], bpy.data.materials["sphere_touch"]] if spheres else []
    touching = np.zeros((n, 0), dtype=bool)
    if spheres:
        idx = [names.index(s["body"]) if s["body"] in names else 0 for s in spheres]
        centres = np.stack([p[:, k] + np.einsum("fij,j->fi", R[:, k], s["pos"]) for k, s in zip(idx, spheres)], axis=1)
        touching = sphere_touching(centres, [s["radius"] for s in spheres])          # (frames, n_spheres)
    mus = None
    usable = [m for m in (motion.get("muscles") or []) if all(b in names for b in m["bodies"])] if muscles else []
    if usable:
        body_of = np.array([names.index(b) for m in usable for b in m["bodies"]])
        local = np.concatenate([m["points"] for m in usable])
        sizes = np.cumsum([0] + [len(m["points"]) for m in usable])
        ends = np.array([(i, i + 1) for k in range(len(usable)) for i in range(sizes[k], sizes[k + 1] - 1)])
        seg_muscle = np.array([k for k in range(len(usable)) for _ in range(sizes[k + 1] - sizes[k] - 1)])
        act = motion.get("activation")
        if act is not None:
            act = np.asarray(act, dtype=float)[:, [i for i, m in enumerate(motion["muscles"]) if any(m is u for u in usable)]]
        act_scale = 1.0 if act is None else float(activation_max or max(float(np.max(act)), 1e-6))
        mus = _muscle_object(bpy, scene, len(ends), 6, muscle_alpha)
    feet = motion.get("feet") if force_vectors else None
    arrows = _force_object(bpy, scene, len(feet["names"]), 8, FORCE_COLOR) if feet is not None else None
    cam.data.lens = focal_length
    cam.data.sensor_width = 36.0
    offset = np.asarray(CAMERAS[camera] if isinstance(camera, str) else camera, dtype=float)
    follow = smooth_follow(_C @ p[:, pelvis, :].T, fps)            # (3, frames) in Blender axes
    follow[2] = 0.75 * np.mean(follow[2])                          # level, aimed between pelvis and knees

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if still_frame is not None:
        frames = [int(still_frame) % n]
    else:
        frames = range(n)
    tmp = Path(frames_dir) if frames_dir else Path(tempfile.mkdtemp(prefix="biosym_render_"))
    tmp.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    bodies = [(objs, names.index(b)) for b, objs in objects.items() if b in names]
    for i in frames:
        for objs, k in bodies:
            for ob in objs:
                _pose(ob, R[i, k], p[i, k])
        for j, ob in enumerate(sph_obs):
            ob.data.materials[0] = sph_mats[int(touching[i, ob["sphere_index"]])]
        if mus is not None:
            world = p[i, body_of] + np.einsum("nij,nj->ni", R[i, body_of], local)               # OpenSim frame
            verts = tube_vertices((world @ _C.T)[ends], muscle_radius)
            a = np.full(len(usable), 0.5) if act is None else act[i] / act_scale
            rgb = np.array([_hex_to_linear(c) for c in activation_colors(a)])[seg_muscle]       # linear, per segment
            col = np.concatenate([np.repeat(rgb, 12, axis=0), np.ones((len(rgb) * 12, 1))], axis=1)
            mus.data.vertices.foreach_set("co", verts.astype(np.float32).ravel())
            mus.data.color_attributes["act"].data.foreach_set("color", col.astype(np.float32).ravel())
            mus.data.update()
        if arrows is not None:
            vec = feet["force"][i] * force_scale * feet["visible"][i][:, None]
            verts, _ = viewer3d.arrow_mesh(feet["origin"][i], vec)
            arrows.data.vertices.foreach_set("co", (verts @ _C.T).astype(np.float32).ravel())
            arrows.data.update()
        target = follow[:, i]
        _aim(cam, target + offset, target)
        floor.location = (round(target[0]), round(target[1]), 0.0)
        scene.render.filepath = str(out if still_frame is not None else tmp / f"frame_{i:05d}.png")
        bpy.ops.render.render(write_still=True)
    if still_frame is not None:
        return out
    for fmt in formats:
        _encode(tmp, out.with_suffix(f".{fmt}"), fps)
    if poster is not None:
        k = int(round(float(poster) * (n - 1)))
        shutil.copyfile(tmp / f"frame_{k:05d}.png", out.with_suffix(".png"))
    if not frames_dir:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def render_video(model, solution, path, cycles=3, geometry_dir=None, settings=None, fps=30, slowdown=1.0, **kwargs):
    """
    Render the model's meshes along a solution to a video (or one frame to a PNG) with Blender.

    To render several times from one model, call `prepare_motion` once and `render_motion` per output.

    Parameters
    ----------
    model : BiosymModel
        Built model whose ``.osim`` file has mesh geometry (see `viewer3d.find_geometry_dir`).
    solution : Solution or tuple or str or Path
        See `prepare_motion`.
    path : str or Path
        Output file: ``.mp4`` for a video, ``.png`` with ``still_frame``.
    cycles : int, optional
        Periodic cycles to play. Default 3.
    geometry_dir : str or Path, optional
        Mesh folder, found next to the model when omitted.
    settings : dict, optional
        The problem settings saved with the result; a half-cycle problem is expanded to the full cycle.
    fps : float, optional
        Frames per second. Default 30.
    slowdown : float, optional
        Playback time per unit of motion time (2 is half speed). Default 1.
    **kwargs
        Passed to `render_motion` (``size``, ``background``, ``camera``, ``contact_spheres``, ``still_frame`` ...).

    Returns
    -------
        The path written.
    """
    _bpy()                                  # fail early, before the (slow) kinematics
    motion = prepare_motion(model, solution, cycles, geometry_dir, settings, fps, slowdown)
    return render_motion(motion, path, **kwargs)


def _encode(frames, out, fps, mp4_crf=20, webm_crf=32):
    """H.264 mp4 or VP9 webm (by the suffix of ``out``) from the PNG frames of a folder, with ffmpeg (``imageio-ffmpeg``'s binary, or ``ffmpeg`` on the PATH)."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError as exc:
            raise RuntimeError("Encoding needs ffmpeg on the PATH (or `pip install imageio-ffmpeg`); "
                               f"the frames are in {frames}.") from exc
    head = [exe, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(Path(frames) / "frame_%05d.png")]
    if Path(out).suffix == ".webm":
        codec = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-b:v", "0", "-crf", str(webm_crf), "-row-mt", "1",
                 "-deadline", "good", "-cpu-used", "2", "-an"]
    else:
        codec = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(mp4_crf), "-movflags", "+faststart", "-an"]
    cmd = head + codec + [str(out)]
    subprocess.run(cmd, check=True)


def main(argv=None):
    """Command line: ``biosym-render MODEL.yaml SOLUTION.pkl out.mp4``."""
    import argparse

    ap = argparse.ArgumentParser(description="Render a biosym solution to a video with Blender.")
    ap.add_argument("model", help="model yaml")
    ap.add_argument("solution", help="solution pickle")
    ap.add_argument("out", help="output .mp4 (or .png with --frame)")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--geometry", default=None, help="mesh folder (found next to the model if omitted)")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--slowdown", type=float, default=1.0)
    ap.add_argument("--background", default=DOCS_DARK_BACKGROUND, help="hex colour; default the dark docs theme")
    ap.add_argument("--camera", default="three_quarter", choices=sorted(CAMERAS))
    ap.add_argument("--frame", type=int, default=None, help="render only this frame, to a PNG")
    ap.add_argument("--spheres", action="store_true", help="also draw the contact spheres")
    ap.add_argument("--muscles", action="store_true", help="also draw the muscles, coloured by activation")
    ap.add_argument("--no-force-vectors", action="store_true", help="do not draw the ground reaction force arrows")
    ap.add_argument("--webm", action="store_true", help="also write a VP9 .webm next to the mp4")
    args = ap.parse_args(argv)
    from biosym.model.model import BiosymModel

    model = BiosymModel(args.model, compile_eom=False, fit_muscle_paths=False)
    w, h = (int(x) for x in args.size.lower().split("x"))
    print(render_video(model, args.solution, args.out, cycles=args.cycles, geometry_dir=args.geometry, size=(w, h),
                       fps=args.fps, slowdown=args.slowdown, background=args.background, camera=args.camera,
                       still_frame=args.frame, contact_spheres=args.spheres, muscles=args.muscles, force_vectors=not args.no_force_vectors,
                       formats=("mp4", "webm") if args.webm else ("mp4",)))


if __name__ == "__main__":
    main()
