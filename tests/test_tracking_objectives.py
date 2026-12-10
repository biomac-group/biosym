"""Regression checks for tracking objectives with develop's reduced states."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from biosym.objectives import track_angles, track_grf
from biosym.utils.states import Constants, Globals, States
from biosym.utils.tracking_data import TrackingData


def _tracking_data(kind, names, means, variances):
    """Build processed signals with explicit means and variances."""
    rows = [
        dict(type=kind, name=name, mean=np.array(mean), var=np.array(var))
        for name, mean, var in zip(names, means, variances)
    ]
    return TrackingData(pd.DataFrame(rows).reindex(columns=TrackingData.VARIABLE_COLUMNS))


@pytest.mark.parametrize("excluded", ["pelvis_tx", "q_pelvis_tx"])
def test_angle_aliases_exclusions_and_variance_weighting(excluded):
    data = _tracking_data("angle", ["hip_flexion_r"], [[1., 2.]], [[4., 4.]])
    model = SimpleNamespace(coordinates=SimpleNamespace(names=["q_pelvis_tx", "q_hip_r"]))
    objective = track_angles.Objective(
        model, {"nnodes": 2}, tracking_data=data, exclude=[excluded]
    )
    states = States(q=jnp.array([[99., 3.], [99., 4.]]))
    globals_ = Globals()
    assert float(objective.get_objfun()(states, globals_)) == pytest.approx(1.)
    gradient, _ = objective.get_gradient()(states, globals_)
    np.testing.assert_allclose(gradient.q, [[0., .5], [0., .5]], rtol=1e-6)


def test_grf_uses_derived_forces_in_selected_channel_order():
    data = _tracking_data(
        "GRF", ["1_ground_force_vy", "ground_force_vy"],
        [[3., 5.], [1., 2.]], [[1., 1.], [1., 1.]],
    )
    model = SimpleNamespace(
        accs=SimpleNamespace(n=1), tau=SimpleNamespace(n=0),
        ext_forces=SimpleNamespace(n=2, names=["f_foot_r_y", "f_foot_l_y"]),
        ext_torques=SimpleNamespace(n=0), default_constants=Constants(),
        run={
            "gc_model": lambda s, c: (jnp.array([s.q[0], 2 * s.q[0]]), jnp.zeros(0)),
            "actuator_model": lambda s, c, **kwargs: jnp.zeros(0),
        },
    )
    objective = track_grf.Objective(
        model, {"nnodes": 2}, tracking_data=data,
        grfs=["1_ground_force_vy", "ground_force_vy"],
    )
    # Forces are absent from the optimization states and must be derived.
    states = States(q=jnp.array([[1.], [2.]]), qd=jnp.zeros((2, 1)))
    assert states.ext_forces is None
    assert objective.grf_groups == ((1,), (0,))
    assert float(objective.get_objfun()(states, Globals())) == pytest.approx(.5)
    gradient, _ = objective.get_gradient()(states, Globals())
    np.testing.assert_allclose(gradient.q, [[-1.], [-1.]], rtol=1e-6)


def test_marker_tracking_materializes_reduced_states():
    from biosym.objectives import track_markers

    data = _tracking_data("marker", ["heel", "heel"], [[0., 0.], [0., 0.]], [[1., 1.], [1., 1.]])
    data.variables["source_name"] = ["heel_X", "heel_Y"]

    def marker_fk(states, constants):
        # Compiled model functions expect every model-state field, even when
        # a position calculation does not use accelerations or forces.
        assert states.qdd is not None
        assert states.tau is not None
        assert states.ext_forces is not None
        assert states.ext_torques is not None
        return jnp.array([[states.q[0], 0., 0.]])

    model = SimpleNamespace(
        markers_parsed={"base_names": ["marker_heel"]},
        accs=SimpleNamespace(n=1), tau=SimpleNamespace(n=0),
        ext_forces=SimpleNamespace(n=0), ext_torques=SimpleNamespace(n=0),
        default_constants=Constants(), run={"FK_marker": marker_fk},
    )
    objective = track_markers.Objective(
        model, {"nnodes": 2}, tracking_data=data, markers=["heel"]
    )
    states = States(q=jnp.array([[1.], [2.]]), qd=jnp.zeros((2, 1)))
    assert np.isfinite(objective.get_objfun()(states, Globals()))
    gradient, _ = objective.get_gradient()(states, Globals())
    assert np.isfinite(gradient.q).all()
    assert np.any(gradient.q != 0)
