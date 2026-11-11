"""Tests of the Blender rendering helpers; the render itself needs ``bpy`` and is marked slow."""

import importlib.util

import numpy as np
import pytest

from biosym.results import render

HAS_BPY = importlib.util.find_spec("bpy") is not None


def test_resample_endpoints_and_length():
    t = np.linspace(0.0, 1.0, 11)
    q = np.stack([t, 2.0 * t], axis=1)
    out = render.resample(q, t, fps=30)
    assert out.shape == (31, 2)
    np.testing.assert_allclose(out[0], q[0])
    np.testing.assert_allclose(out[-1], q[-1])
    np.testing.assert_allclose(out[:, 1], 2.0 * out[:, 0], atol=1e-12)


def test_resample_slowdown_doubles_frames():
    t = np.linspace(0.0, 1.0, 5)
    q = t[:, None]
    assert len(render.resample(q, t, 30, slowdown=2.0)) == 61


def test_hex_to_linear():
    np.testing.assert_allclose(render._hex_to_linear("#ffffff"), (1.0, 1.0, 1.0))
    np.testing.assert_allclose(render._hex_to_linear("#000000"), (0.0, 0.0, 0.0))
    np.testing.assert_allclose(render._hex_to_linear((0.5, 0.5, 0.5)), (0.21404114,) * 3, atol=1e-6)
    lin = render._hex_to_linear(render.DOCS_DARK_BACKGROUND)
    assert lin[2] > lin[1] > lin[0] > 0.0          # #14181e is a dark blue-grey


def test_axes_matrix_is_a_proper_rotation():
    C = render._C
    np.testing.assert_allclose(C @ C.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(C), 1.0)
    np.testing.assert_allclose(C @ [1, 0, 0], [1, 0, 0])      # forward stays forward
    np.testing.assert_allclose(C @ [0, 1, 0], [0, 0, 1])      # OpenSim up is Blender up
    np.testing.assert_allclose(C @ [0, 0, 1], [0, -1, 0])     # OpenSim right is Blender -y (right of a forward x)


def test_smooth_follow_keeps_linear_motion():
    n = 90
    x = np.linspace(0.0, 4.0, n)
    pts = np.stack([x, np.zeros(n), np.ones(n)])
    np.testing.assert_allclose(render.smooth_follow(pts, 30), pts, atol=1e-12)
    wobble = pts + np.stack([np.zeros(n), 0.05 * np.sin(np.arange(n) * 2.0 * np.pi / 15), np.zeros(n)])
    assert np.ptp(render.smooth_follow(wobble, 30)[1]) < np.ptp(wobble[1])


@pytest.mark.skipif(HAS_BPY, reason="bpy is installed")
def test_missing_bpy_message():
    with pytest.raises(ImportError, match=r"biosym\[render\]"):
        render._bpy()


@pytest.mark.slow
@pytest.mark.skipif(not HAS_BPY, reason="needs bpy (pip install biosym[render])")
def test_render_smoke(tmp_path):
    """A one-body, one-triangle scene renders to a PNG with the requested background colour."""
    from PIL import Image

    tri = {"name": "tri", "body": "pelvis", "vertices": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32),
           "faces": np.array([[0, 1, 2]], np.int32)}
    R = np.tile(np.eye(3), (2, 1, 1, 1))
    p = np.zeros((2, 1, 3))
    p[:, 0, 1] = 1.0
    motion = {"meshes": [tri], "spheres": [], "names": ["pelvis"], "R": R, "p": p, "fps": 30}
    out = render.render_motion(motion, tmp_path / "s.png", size=(64, 36), samples=1, still_frame=0)
    px = Image.open(out).convert("RGB").getpixel((1, 1))
    assert px == (20, 24, 30)


def test_activation_colors_match_viewer_map():
    from biosym.results import viewer3d

    c = render.activation_colors([0.0, 1.0, 0.5, 2.0, -1.0])
    np.testing.assert_allclose(c[0] * 255, viewer3d.Viewer.MUSCLE_REST)
    np.testing.assert_allclose(c[1] * 255, viewer3d.Viewer.MUSCLE_ACTIVE)
    np.testing.assert_allclose(c[2] * 255, 0.5 * (viewer3d.Viewer.MUSCLE_REST + viewer3d.Viewer.MUSCLE_ACTIVE))
    np.testing.assert_allclose(c[3], c[1])          # clipped
    np.testing.assert_allclose(c[4], c[0])
    assert render.activation_colors(np.zeros((4, 3))).shape == (4, 3, 3)


def test_sphere_touching_matches_viewer_rule():
    centres = np.array([[0.0, 0.05, 0.0], [0.0, 0.03, 0.0], [1.0, 0.10, 2.0]])
    np.testing.assert_array_equal(render.sphere_touching(centres, 0.04), [False, True, False])
    np.testing.assert_array_equal(render.sphere_touching(centres[None], [0.04, 0.04, 0.2]), [[False, True, True]])


def test_tube_geometry():
    seg = np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]])
    v = render.tube_vertices(seg, 0.01, sides=6)
    assert v.shape == (24, 3)
    ring = v[:6] - seg[0, 0]
    np.testing.assert_allclose(np.linalg.norm(ring, axis=1), 0.01)
    np.testing.assert_allclose(ring @ [0.0, 1.0, 0.0], 0.0, atol=1e-12)          # ring is normal to the segment
    np.testing.assert_allclose(v[6:12] - v[:6], [[0.0, 1.0, 0.0]] * 6, atol=1e-12)
    np.testing.assert_allclose(v[12:], 1.0)                                       # zero-length collapses to a point
    f = render.tube_faces(2, 6)
    assert f.shape == (12, 4) and f.max() == 23 and f.min() == 0


def test_foot_forces_cop_and_visibility():
    from biosym.results import viewer3d

    bodies = ["calcn_r", "toes_r", "calcn_l"]
    pos = np.zeros((2, 3, 3))
    pos[:, 0] = [0.0, 0.05, 0.1]
    pos[:, 1] = [0.2, 0.02, 0.1]
    pos[:, 2] = [0.0, 0.05, -0.1]
    w = np.zeros((2, 3, 6))
    # frame 0: 1 BW on each right body at (0, 0, 0.1) and (0.2, 0, 0.1); frame 1: the right foot is unloaded
    for b, x in ((0, 0.0), (1, 0.2)):
        w[0, b, :3] = [0.0, 1.0, 0.0]
        w[0, b, 3:] = np.cross([x, 0.0, 0.1] - pos[0, b], [0.0, 1.0, 0.0])      # moment about the body origin
    out = viewer3d.foot_forces(w, pos, bodies)
    assert out["names"] == ["right", "left"]
    np.testing.assert_allclose(out["force"][0, 0], [0.0, 2.0, 0.0])
    np.testing.assert_allclose(out["origin"][0, 0], [0.1, 0.0, 0.1], atol=1e-12)        # force-weighted mean
    assert out["visible"].tolist() == [[True, False], [False, False]]


def test_foot_groups_join_the_feet_and_keep_the_hands_apart():
    from biosym.results import viewer3d

    bodies = ["calcn_r", "toes_r", "calcn_l", "toes_l", "hand_r", "hand_l", "default"]
    assert viewer3d.foot_groups(bodies) == [("right", [0, 1]), ("left", [2, 3]), ("hand_r", [4]), ("hand_l", [5]),
                                            ("default", [6])]
    assert viewer3d.foot_groups(["foot_r", "foot_l"]) == [("right", [0]), ("left", [1])]


def test_arrow_mesh_geometry():
    from biosym.results import viewer3d

    v, f = viewer3d.arrow_mesh([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0]], sides=8)
    assert v.shape == (50, 3) and f.shape == (80, 3) and f.max() == 49
    np.testing.assert_allclose(v[24], [0.0, 0.5, 0.0])                       # tip of the first arrow
    np.testing.assert_allclose(v[25:], 1.0)                                  # a zero vector collapses to a point


def test_mirror_wrench_swaps_sides_and_reflects():
    from biosym.results import viewer3d

    w = np.zeros((1, 2, 6))
    w[0, 0] = [1, 2, 3, 4, 5, 6]
    out = viewer3d.mirror_wrench(w, ["calcn_r", "calcn_l"])
    np.testing.assert_allclose(out[0, 1], [1, 2, -3, -4, -5, 6])
    np.testing.assert_allclose(out[0, 0], 0.0)
