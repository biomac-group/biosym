"""Choice of the states of an implicit contact model: per-body wrench (default) or force + centre of pressure."""

import jax.numpy as jnp
import numpy as np
import pytest

from biosym.model.contact.implicit_contact import ImplicitContact


class _Inner:
    def get_bodies(self):
        return ["calcn_r", "calcn_l"]

    def get_n_constants(self):
        return 0


def _contact(states):
    c = ImplicitContact(_Inner(), states=states)
    c._body_weight = 700.0
    return c


def test_wrench_is_the_default_layout():
    c = ImplicitContact(_Inner())
    assert c.get_n_states() == 12 and c.state_vector[:6] == [f"gc_calcn_r_{k}" for k in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]
    lo, hi = c.state_bounds()
    assert np.all(lo == -1e3) and np.all(hi == 1e3)


def test_cop_layout_names_and_bounds():
    c = _contact("cop")
    assert c.get_n_states() == 14
    assert c.state_vector[:7] == [f"gc_calcn_r_{k}" for k in ("Fx", "Fy", "Fz", "Rx", "Ry", "Rz", "My")]
    lo, hi = c.state_bounds()
    lo, hi = lo.reshape(2, 7), hi.reshape(2, 7)
    assert np.allclose(hi[:, 3], 1.0) and np.allclose(hi[:, 4], 2.0) and np.allclose(lo[:, 5], -1.0) and np.all(hi[:, 6] == 1e3)
    with pytest.raises(ValueError):
        ImplicitContact(_Inner(), states="pressure")


def test_cop_states_give_back_the_wrench_they_were_made_from():
    c = _contact("cop")
    rng = np.random.default_rng(1)
    wrench = rng.normal(size=(5, 2, 6))
    wrench[..., 1] = np.abs(wrench[..., 1]) + 0.2                      # loaded: vertical force > 0
    height = rng.uniform(0.05, 0.12, size=(5, 2))
    gc = c._cop_from_wrench(jnp.asarray(wrench), jnp.asarray(height))
    assert gc.shape == (5, 2, 7) and np.allclose(gc[..., 4], -height)           # on the ground plane
    back = c._wrench(gc.reshape(5, -1))
    assert np.allclose(back[..., :3], wrench[..., :3])
    # the moment is reproduced exactly (the vertical free moment takes what a point force cannot)
    assert np.allclose(back, wrench, atol=1e-10)


def test_cop_of_an_unloaded_body_is_at_the_origin_and_finite():
    c = _contact("cop")
    gc = c._cop_from_wrench(jnp.zeros((1, 2, 6)), jnp.full((1, 2), 0.1))
    assert np.all(np.isfinite(gc)) and np.allclose(gc[..., 3], 0.0) and np.allclose(gc[..., 5], 0.0)


def test_cop_forward_reads_force_and_cross_product_moment():
    c = _contact("cop")
    gc = np.zeros((1, 14))
    gc[0, :7] = [0.1, 1.0, 0.2, 0.05, -0.1, 0.02, 0.3]        # F, R, free moment of the right foot
    class _S:
        gc_model = jnp.asarray(gc)
    force, moment = c.forward(_S, None, None)
    f = np.array([0.1, 1.0, 0.2]); r = np.array([0.05, -0.1, 0.02])
    assert np.allclose(force[0, 0], f * 700.0)
    assert np.allclose(moment[0, 0], (np.cross(r, f) + [0, 0.3, 0]) * 700.0)


def test_mirror_signs_flip_the_lateral_centre_of_pressure():
    from biosym.constraints.periodicity import get_symmetry_signs

    class _M:
        coordinates = type("C", (), {"names": ["q_a"]})()
        speeds = type("S", (), {"names": ["qd_a"]})()
        contact_model = _contact("cop")
        actuator_model = None
    signs = get_symmetry_signs(_M())
    names = ["q_a", "qd_a"] + _M.contact_model.state_vector
    flipped = {n.rsplit("_", 1)[1] for n, s in zip(names, signs) if s < 0 and n.startswith("gc_")}
    assert flipped == {"Fz", "Rz", "My"}
