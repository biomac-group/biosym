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


# --- signs of the mirror -------------------------------------------------------------------
from types import SimpleNamespace  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from biosym.constraints.periodicity import confun, get_symmetry_signs, jacobian_per  # noqa: E402


def _stub_model():
    return SimpleNamespace(
        coordinates=SimpleNamespace(names=["q_pelvis_rotation", "q_hip_flexion_r", "q_hip_flexion_l", "q_lumbar_bending"]),
        speeds=SimpleNamespace(names=["qd_pelvis_rotation", "qd_hip_flexion_r", "qd_hip_flexion_l", "qd_lumbar_bending"]),
        contact_model=SimpleNamespace(get_n_states=lambda: 0, state_vector=[]),
        actuator_model=SimpleNamespace(get_n_states=lambda: 2, state_vector=["Lce_vas_lat_r", "Lce_vas_lat_l"]),
    )


def test_signs_flip_the_named_coordinates_and_their_velocities_only():
    sign = get_symmetry_signs(_stub_model(), ["pelvis_rotation", "q_lumbar_bending"])
    assert sign.tolist() == [-1, 1, 1, -1, -1, 1, 1, -1, 1, 1]          # q (4), qd (4), muscle states (2)
    assert get_symmetry_signs(_stub_model()).tolist() == [1] * 10


def test_unknown_negate_name_is_an_error():
    import pytest

    with pytest.raises(ValueError, match="not coordinates"):
        get_symmetry_signs(_stub_model(), ["pelvis_rotatoin"])


def test_periodicity_constraint_and_jacobian_carry_the_signs():
    perm = jnp.array([0, 2, 1, 3])
    sign = jnp.array([-1.0, 1.0, 1.0, -1.0])
    dims = jnp.arange(4)
    x0 = jnp.array([0.3, 1.0, 2.0, -0.4])
    xn = jnp.array([-0.3, 2.0, 1.0, 0.4])                         # exactly sign * xn[perm] == x0
    states = [SimpleNamespace(flatten=lambda a=x0: a, size=lambda: 4), SimpleNamespace(flatten=lambda a=xn: a, size=lambda: 4)]
    np.testing.assert_allclose(np.asarray(confun(states, None, dims, perm, sign)), 0.0, atol=1e-15)
    r, c, d = jacobian_per(states, None, dims, perm, sign, 2, {})
    assert np.asarray(d).tolist() == [1, 1, 1, 1, 1, -1, -1, 1]   # -sign on the last-node entries
    assert np.asarray(c).tolist()[4:] == [4, 6, 5, 7]            # last node block starts at 4, permuted columns
