"""A coordinate actuator puts its generalized force on the coordinate it names, whatever other joints the model has."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from biosym.model.actuators.actuator_models.coordinate_actuator import CoordinateActuator


def _model():
    # "locked" and "driven" are joints of the model without a coordinate: they come before "arm_r" in the joint list, so
    # the position of a joint there is not its coordinate index
    joints = [{"name": n} for n in ("locked", "hip", "driven", "arm_r", "arm_l")]
    return SimpleNamespace(dicts={"joints": joints}, coordinates=SimpleNamespace(names=["q_hip", "q_arm_r", "q_arm_l"], n=3))


def _actuator():
    return CoordinateActuator([{"name": "arm_r_act", "joint": "arm_r", "min": -5.0, "max": 5.0, "optimal_force": 10.0},
                               {"name": "arm_l_act", "joint": "arm_l", "min": -5.0, "max": 5.0, "optimal_force": 10.0}])


def test_force_lands_on_the_named_coordinate():
    states = SimpleNamespace(actuator_model=jnp.array([1.0, -2.0]))
    out = np.asarray(_actuator().forward(states, None, _model()))
    np.testing.assert_allclose(out, [0.0, 10.0, -20.0])          # torque = control * optimal_force on arm_r, arm_l


def test_batched_states():
    states = SimpleNamespace(actuator_model=jnp.array([[1.0, 0.0], [0.0, 1.0]]))
    out = np.asarray(_actuator().forward(states, None, _model()))
    np.testing.assert_allclose(out, [[0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])


def test_unknown_coordinate_is_an_error():
    act = CoordinateActuator([{"name": "x", "joint": "locked", "min": -1.0, "max": 1.0}])
    with pytest.raises(ValueError, match="no coordinate"):
        act.forward(SimpleNamespace(actuator_model=jnp.array([1.0])), None, _model())
