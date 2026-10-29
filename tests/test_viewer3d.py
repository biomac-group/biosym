"""Viewer: mesh loading, geometry lookup, motion tiling, poses and the server."""

import socket
from types import SimpleNamespace

import numpy as np
import pytest

from biosym.model.model import BiosymModel
from biosym.results import viewer3d as V

VTP = """<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">
 <PolyData>
  <Piece NumberOfPoints="4" NumberOfVerts="0" NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="1">
   <Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">
    0 0 0  1 0 0  1 1 0  0 1 0
   </DataArray></Points>
   <Polys>
    <DataArray type="Int32" Name="connectivity" format="ascii">0 1 2 3</DataArray>
    <DataArray type="Int32" Name="offsets" format="ascii">4</DataArray>
   </Polys>
  </Piece>
 </PolyData>
</VTKFile>
"""

OSIM = """<OpenSimDocument><Model><BodySet><objects>
 <Body name="link">
  <VisibleObject><scale_factors>2 2 2</scale_factors><GeometrySet><objects>
   <DisplayGeometry><geometry_file>quad.vtp</geometry_file>
    <transform>0 0 0 0.5 0 0</transform><scale_factors>1 1 1</scale_factors></DisplayGeometry>
   <DisplayGeometry><geometry_file>missing.vtp</geometry_file></DisplayGeometry>
  </objects></GeometrySet></VisibleObject>
 </Body></objects></BodySet></Model></OpenSimDocument>
"""


def test_read_vtp_triangulates_quads(tmp_path):
    (tmp_path / "quad.vtp").write_text(VTP)
    v, f = V.read_vtp(tmp_path / "quad.vtp")
    assert v.shape == (4, 3) and f.shape == (2, 3)
    assert sorted(map(tuple, f.tolist())) == [(0, 1, 2), (0, 2, 3)]


def test_load_model_meshes_applies_scale_and_transform(tmp_path):
    (tmp_path / "quad.vtp").write_text(VTP)
    (tmp_path / "m.osim").write_text(OSIM)
    meshes = V.load_model_meshes(tmp_path / "m.osim", tmp_path)
    assert [m["body"] for m in meshes] == ["link"]          # the missing file is skipped
    v = meshes[0]["vertices"]
    np.testing.assert_allclose(v.max(axis=0), [2.5, 2.0, 0.0])   # scaled by 2, shifted by 0.5
    assert v.dtype == np.float32 and meshes[0]["faces"].dtype == np.int32


def test_find_geometry_dir_order(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    (model_dir / "Geometry").mkdir(parents=True)
    monkeypatch.delenv("BIOSYM_GEOMETRY_DIR", raising=False)
    assert V.find_geometry_dir(model_dir / "a.osim") == (model_dir / "Geometry").resolve()
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv("BIOSYM_GEOMETRY_DIR", str(other))
    assert V.find_geometry_dir(model_dir / "a.osim") == other
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    assert V.find_geometry_dir(model_dir / "a.osim", explicit) == explicit
    monkeypatch.delenv("BIOSYM_GEOMETRY_DIR")
    assert V.find_geometry_dir(tmp_path / "nowhere" / "a.osim") is None


def test_motion_from_solution_tiles_cycles():
    model = SimpleNamespace(coordinates=SimpleNamespace(names=["q_pelvis_tx", "q_knee"]))
    q = np.array([[0.0, 1.0], [0.5, 2.0], [1.0, 1.0]])           # last node = first + one stride
    sol = (SimpleNamespace(q=q), SimpleNamespace(dur=np.array([2.0]), speed=np.array([0.5])))
    qq, t, meta = V.motion_from_solution(sol, model, cycles=3)
    assert qq.shape == (7, 2)                                     # 2 nodes x 3 cycles + closing node
    np.testing.assert_allclose(qq[:, 0], [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    np.testing.assert_allclose(t, np.arange(7) * 1.0)
    assert meta["dur"] == 2.0 and meta["speed"] == 0.5


@pytest.fixture(scope="module")
def pendulum():
    return BiosymModel("tests/models/pendulum_3d.xml", compile_eom=False)


def test_body_poses_match_model_fk(pendulum):
    q = np.random.default_rng(0).uniform(-0.5, 0.5, (3, pendulum.coordinates.n))
    names, R, p = V.body_poses(pendulum, q)
    for k in range(3):
        state = pendulum.default_states.replace(q=q[k])
        fk = dict(zip(pendulum.fk_body_names,
                      np.asarray(pendulum.run["FK"](state, pendulum.default_constants)).reshape(-1, 3)))
        for i, name in enumerate(names):
            np.testing.assert_allclose(p[k, i], fk[name], atol=1e-9)
    np.testing.assert_allclose(R @ np.swapaxes(R, -1, -2), np.broadcast_to(np.eye(3), R.shape), atol=1e-6)


def test_viewer_serves_stick_figure_without_geometry(pendulum):
    pytest.importorskip("viser")
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    q = np.zeros((5, pendulum.coordinates.n))
    viewer = V.Viewer(pendulum, q, np.arange(5) * 0.1, meshes=[], port=port)
    try:
        assert viewer._bones                      # stick-figure fallback
        viewer.show(3)
        assert viewer.n == 5
    finally:
        viewer.close()


OSIM4 = """<OpenSimDocument Version="40600"><Model><BodySet><objects>
 <Body name="link"><attached_geometry>
   <Mesh name="g1"><socket_frame>..</socket_frame><scale_factors>2 2 2</scale_factors><mesh_file>quad.vtp</mesh_file></Mesh>
   <Mesh name="g2"><socket_frame>../offset_frame</socket_frame><scale_factors>1 1 1</scale_factors><mesh_file>quad.vtp</mesh_file></Mesh>
 </attached_geometry></Body></objects></BodySet></Model></OpenSimDocument>
"""


def test_load_model_meshes_reads_opensim4_attached_geometry(tmp_path):
    (tmp_path / "quad.vtp").write_text(VTP)
    (tmp_path / "m4.osim").write_text(OSIM4)
    meshes = V.load_model_meshes(tmp_path / "m4.osim", tmp_path)
    assert len(meshes) == 1                                   # the offset-frame mesh is not supported
    np.testing.assert_allclose(meshes[0]["vertices"].max(axis=0), [2.0, 2.0, 0.0])


def test_save_still_writes_png(pendulum, tmp_path):
    out = V.save_still(pendulum, np.zeros((3, pendulum.coordinates.n)), tmp_path / "still.png", meshes=[], frame=1)
    assert out.exists() and out.stat().st_size > 1000
