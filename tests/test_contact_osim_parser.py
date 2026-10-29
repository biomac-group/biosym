"""SmoothSphereHalfSpaceForce entries of an .osim become one batched Hunt-Crossley model."""

from biosym.model.contact import contact_parser as cp
from biosym.model.contact.contact_models.contact_huntcrossley import HuntCrossley


def _geos(n):
    out = [{"name": "floor", "type": "ContactHalfSpace", "parent_body": "ground",
            "location": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, -1.5707963], "parameters": {}}]
    out += [{"name": f"s{i}", "type": "ContactSphere", "parent_body": "calcn_r",
             "location": [0.01 * i, -0.01, 0.0], "orientation": [0.0, 0.0, 0.0],
             "parameters": {"radius": "0.032"}} for i in range(n)]
    return out


def _force(i, **extra):
    params = {"socket_sphere": f"/contactgeometryset/s{i}", "socket_half_space": "/contactgeometryset/floor",
              "stiffness": "1e6", "dissipation": "2.0", "static_friction": "0.8", "dynamic_friction": "0.8",
              "viscous_friction": "0.5", "transition_velocity": "0.2", "hertz_smoothing": "1000"}
    params.update(extra)
    return {"name": f"f{i}", "type": "SmoothSphereHalfSpaceForce", "parameters": params}


def test_forces_with_equal_parameters_are_batched():
    model = cp.get_from_osim(_geos(4), [_force(i) for i in range(4)])
    assert isinstance(model, HuntCrossley)
    assert len(model.pairs) == 4
    assert model.c == 2.0 and model.us == 0.8 and model.uv == 0.5
    assert model.eps_depth == 1e-3                     # 1 / hertz_smoothing


def test_different_parameters_stay_separate():
    forces = [_force(0), _force(1, stiffness="2e6")]
    model = cp.get_from_osim(_geos(2), forces)
    assert len(model.models) == 2


def test_xml_override_carries_smoothing_constants(tmp_path):
    """An extra contact XML can set the smoothing constants the .osim cannot hold."""
    xml = tmp_path / "contact.xml"
    xml.write_text("""<ground_contact_model force_law="huntcrossley">
  <default><contact_point name="default" body="default" pos="0 0 0" stiffness="1e6" dissipation="2"
    static_friction="0.8" dynamic_friction="0.8" viscous_friction="0.5" transition_velocity="0.2" eps_depth="1e-3"/></default>
  <geometry type="ContactSphere" name="s0" body="calcn_r" pos="0 -0.01 0" radius="0.032"/>
  <geometry type="ContactSphere" name="s1" body="calcn_r" pos="0.1 -0.01 0" radius="0.032"/>
</ground_contact_model>""")
    model = cp.get_from_xml(str(xml))
    assert isinstance(model, HuntCrossley) and len(model.pairs) == 2
    assert model.eps_depth == 1e-3 and model.c == 2.0
