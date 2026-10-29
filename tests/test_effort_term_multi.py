"""effort_term on a model with muscles and torque actuators, against the closed form of
BioMAC-Sim-Toolbox's effortTermTorques / effortTermMusclesAct."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from biosym.objectives import effort_term


class _Muscles:
    muscle_constants = {"fmax": jnp.array([[100.0], [300.0]]), "lceopt": jnp.array([[0.1], [0.2]])}
    idx = {"Lce": np.array([0, 1]), "a": np.array([2, 3])}
    names = ["m1", "m2"]

    def get_n_states(self): return 6
    def get_n_actuators(self): return 2


class _Torques:
    optimal_force = jnp.array([10.0, 10.0, 10.0])
    actuators = {"a_act": {"coordinate": "a"}, "b_act": {"coordinate": "b"}, "c_act": {"coordinate": "c"}}

    def get_n_states(self): return 3
    def get_n_actuators(self): return 3
    def get_actuators(self): return self.actuators


class _Multi:
    def __init__(self):
        self.models = [_Muscles(), _Torques()]
    def get_n_actuators(self): return 5
    def _member_slices(self):
        return [(self.models[0], 0, 6, 0, 0), (self.models[1], 6, 3, 0, 0)]
    def get_actuators(self):
        # The real MultiActuator cannot merge a muscle member's return value; the
        # objective must not depend on it.
        raise ValueError("dictionary update sequence element #0 has length 3; 2 is required")


def _objective(**kwargs):
    model = SimpleNamespace(actuators=_Multi(), tau=SimpleNamespace(combined_idx=None, n=5))
    return effort_term.Objective(model, {"nnodes": 4}, **kwargs)


def _states(rng):
    return SimpleNamespace(actuator_model=jnp.asarray(rng.uniform(-1, 1, (4, 9))))


def test_torque_term_is_mean_square_of_normalised_control():
    rng = np.random.default_rng(0)
    obj = _objective(select="torques", exponent=2)
    st = _states(rng)
    got = effort_term.objfun(st, None, {"nnodes": 4}, obj._get_info())
    u = np.asarray(st.actuator_model)[:, 6:9] / 10.0                 # control = torque / gear
    expected = np.sum(np.mean(u**2, axis=1)) / 4                       # equal weights, mean over nodes
    np.testing.assert_allclose(float(got), expected)


def test_muscle_term_is_volume_weighted_activation_power():
    rng = np.random.default_rng(1)
    obj = _objective(select="muscles", exponent=3)
    st = _states(rng)
    got = effort_term.objfun(st, None, {"nnodes": 4}, obj._get_info())
    a = np.asarray(st.actuator_model)[:, 2:4]
    w = np.array([100 * 0.1, 300 * 0.2]); w = w / w.sum()
    np.testing.assert_allclose(float(got), np.sum(np.abs(a) ** 3 * w) / 4)


def test_explicit_gear_normalises_when_optimal_force_is_folded_into_bounds():
    """A model file can fold the gear into the control bounds, leaving optimal_force at 1."""
    _Torques.optimal_force = jnp.array([1.0, 1.0, 1.0])
    try:
        rng = np.random.default_rng(2)
        st = _states(rng)
        torque_cols = np.asarray(st.actuator_model)[:, 6:9]
        without = effort_term.objfun(st, None, {"nnodes": 4}, _objective(select="torques", exponent=2)._get_info())
        np.testing.assert_allclose(float(without), np.sum(np.mean(torque_cols**2, axis=1)) / 4)   # no scaling
        gear = effort_term.objfun(st, None, {"nnodes": 4}, _objective(select="torques", exponent=2, gear=10)._get_info())
        np.testing.assert_allclose(float(gear), float(without) / 100)                         # (tau / 10)^2
    finally:
        _Torques.optimal_force = jnp.array([10.0, 10.0, 10.0])
