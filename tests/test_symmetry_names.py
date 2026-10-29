"""Left/right pairing of state names for symmetric periodicity."""

import pytest

from biosym.constraints.periodicity import _mirror_name


@pytest.mark.parametrize("name, expected", [
    ("q_hip_flexion_r", "q_hip_flexion_l"),
    ("Lce_vas_lat_r", "Lce_vas_lat_l"),      # "_lat" must not be read as a side
    ("Lce_lat_gas_l", "Lce_lat_gas_r"),
    ("a_add_long_r", "a_add_long_l"),
    ("Lce_per_long_l", "Lce_per_long_r"),
    ("f_calcn_r_x", "f_calcn_l_x"),          # side in the middle of the name
    ("q_lumbar_extension", None),            # no side
    ("q_pelvis_tx", None),
])
def test_mirror_name(name, expected):
    assert _mirror_name(name) == expected
