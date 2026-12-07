"""MultiActuator: state names and the periodic-wrap mirror across members."""

from types import SimpleNamespace

import numpy as np

from biosym.model.actuators.multi_actuator import MultiActuator


class _Member:
    def __init__(self, names):
        self.state_vector = names

    def get_n_states(self):
        return len(self.state_vector)


def _model(multi):
    return SimpleNamespace(
        coordinates=SimpleNamespace(names=["q_hip_flexion_r", "q_hip_flexion_l"], n=2),
        speeds=SimpleNamespace(names=["qd_hip_flexion_r", "qd_hip_flexion_l"], n=2),
        contact_model=SimpleNamespace(get_n_states=lambda: 0, state_vector=[]),
        actuator_model=multi,
    )


def _multi():
    muscles = _Member(["Lce_vas_lat_r", "Lce_vas_lat_l", "a_vas_lat_r", "a_vas_lat_l"])
    torques = _Member(["torque_arm_flex_r_act", "torque_arm_flex_l_act"])
    return MultiActuator([muscles, torques]), muscles, torques


def test_state_vector_concatenates_members():
    multi, _, _ = _multi()
    assert multi.state_vector[:2] == ["Lce_vas_lat_r", "Lce_vas_lat_l"]
    assert multi.state_vector[-1] == "torque_arm_flex_l_act"


def test_members_know_their_start():
    multi, muscles, torques = _multi()
    assert muscles._state_start == 0 and torques._state_start == 4


def test_symmetric_mirror_pairs_states_across_members():
    multi, _, _ = _multi()
    mirror = np.asarray(multi._periodic_actuator_mirror(
        _model(multi), {"constraints": [{"name": "periodicity", "args": {"symmetry": True}}]}))
    # vas_lat is a stem containing "_l": it must pair r with l, and so must the torques
    assert mirror.tolist() == [1, 0, 3, 2, 5, 4]


def test_non_symmetric_wrap_is_identity_and_no_periodicity_is_none():
    multi, _, _ = _multi()
    model = _model(multi)
    assert np.asarray(multi._periodic_actuator_mirror(
        model, {"constraints": [{"name": "periodicity", "args": {"symmetry": False}}]})).tolist() == list(range(6))
    assert multi._periodic_actuator_mirror(model, {"constraints": [{"name": "dynamics"}]}) is None


def test_dense_reference_nnz_counts_the_wrap_node_block_of_periodic_problems():
    class Constrained(_Member):
        def get_n_constraints(self, *args, **kwargs):
            return 3

    multi = MultiActuator([Constrained(["a_r", "a_l"])])
    model = SimpleNamespace(opt_states=SimpleNamespace(size=lambda: 10))
    # 50 nodes + the wrap node = 51 blocks, plus the duration column
    assert multi._nnz_dense_reference(model, {"nnodes": 50, "nnodes_dur": 51}) == 3 * (51 * 10 + 1)
    assert multi._nnz_dense_reference(model, {"nnodes": 50, "nnodes_dur": 50}) == 3 * (50 * 10 + 1)
