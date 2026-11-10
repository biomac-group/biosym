"""When muscle paths are fitted (`muscle_path_fit_needed`) and `BiosymModel.fit_muscle_paths` (the fit itself is stubbed)."""

import pytest

pytest.importorskip("opensim")

from biosym.model.actuators import actuator_parser as ap  # noqa: E402
from biosym.model.actuators.actuator_models.gait3d_muscle import Gait3dMuscle  # noqa: E402
from biosym.model.actuators.actuator_models.millard2012 import Millard2012  # noqa: E402
from biosym.model.model import BiosymModel  # noqa: E402
from biosym.model.parsers.osim_parser import OsimParser  # noqa: E402

OSIM = "tests/models/gait3d_pelvis213.osim"
FIT = {"L0": 0.4, "coords": ["knee_angle_r"], "q0": [0.0], "exponents": [[1]], "coeffs": [0.02], "ranges": {}}


@pytest.fixture(autouse=True)
def _reset_muscle_model():
    ap.set_muscle_model(None, None)
    yield
    ap.set_muscle_model(None, None)


@pytest.fixture
def stub_fit(monkeypatch, tmp_path):
    """Replace the expensive OpenSim fit by a constant polynomial; list the muscle names it was asked for."""
    monkeypatch.setenv("BIOSYM_CACHE_DIR", str(tmp_path))
    asked = []

    def fake(self, *args, only=None, **kwargs):
        names = [f["name"] for f in self.data["forces"] if only is None or f["name"] in only]
        asked.append(set(names))
        return {n: dict(FIT) for n in names}

    monkeypatch.setattr(OsimParser, "_fit_muscle_paths", fake)
    return asked


def test_rules_of_the_decision():
    force = {"name": "m", "parameters": {}}
    assert ap.muscle_path_fit_needed(True, force)                                   # needs one, has none: fit
    assert not ap.muscle_path_fit_needed(False, force)                              # needs none: no fit
    assert not ap.muscle_path_fit_needed(True, {"name": "m", "parameters": {"_fitted_path": FIT}})   # has one
    assert not ap.muscle_path_fit_needed(True, force, cached={"m": FIT})            # fit cached
    assert ap.muscle_path_fit_needed(True, force, cached={"other": FIT})


def test_muscle_classes_declare_whether_they_need_a_path():
    assert Millard2012.requires_fitted_path and not Gait3dMuscle.requires_fitted_path
    assert ap.muscle_needs_fitted_path("Thelen2003Muscle")
    assert ap.muscle_needs_fitted_path("Millard2012EquilibriumMuscle")
    assert not ap.muscle_needs_fitted_path("CoordinateActuator")
    ap.set_muscle_model("gait3d", "unused.npz")
    assert not ap.muscle_needs_fitted_path("Thelen2003Muscle")       # its path is in the gait3d data file
    assert ap.muscle_needs_fitted_path("Millard2012EquilibriumMuscle")


def test_fit_after_definition_updates_the_model_in_place_and_caches(stub_fit):
    model = BiosymModel(OSIM, compile_eom=False, fit_muscle_paths=False)
    assert not hasattr(model, "actuators") or model.actuators is None or "glut_med1_r" not in model.actuators.names
    assert stub_fit == []

    fitted = model.fit_muscle_paths(["glut_med1_r"])
    assert fitted == ["glut_med1_r"]
    assert "glut_med1_r" in model.actuator_model.names and set(model.muscle_paths) == {"glut_med1_r"}
    assert model.fit_muscle_paths(["glut_med1_r"]) == []                  # has its path now
    assert model.fit_muscle_paths(["glut_med1_r"], force=True) == ["glut_med1_r"]
    assert len(stub_fit) == 2

    stub_fit.clear()
    again = BiosymModel(OSIM, compile_eom=False)                          # auto: the cached fit is found
    assert "glut_med1_r" not in stub_fit[0] and "glut_med2_r" in stub_fit[0]
    assert "glut_med1_r" in again.actuator_model.names
