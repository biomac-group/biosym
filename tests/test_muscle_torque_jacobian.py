"""The opt-in analytic Jacobian of the muscle joint torque must equal autodiff.

`Millard2012.forward` (and so `Thelen2003.forward`) returns
``tau_j = sum_i M_ij(q) F_see_i(Lm_i(q), Lce_i)``. With
``Millard2012.fast_torque_jacobian = True`` the derivative comes from a
``custom_jvp`` instead of differentiating the path-polynomial machinery. The value
and every Jacobian entry must agree with the default implementation to rounding.
"""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from biosym.model.actuators.actuator_models.millard2012 import Millard2012
from biosym.model.actuators.actuator_models.degroote2016 import DeGroote2016
from biosym.model.actuators.actuator_models.thelen2003 import Thelen2003

JOINTS = [f"j{i}" for i in range(6)]


def _muscle_dicts(n=9, seed=0):
    """Synthetic muscles: random multivariate path polynomials over 1-4 joints."""
    rng = np.random.default_rng(seed)
    dicts = []
    for m in range(n):
        k = 1 + m % 4
        coords = [str(c) for c in rng.choice(JOINTS, size=k, replace=False)]
        exps = [e for e in itertools.product(range(4), repeat=k) if 0 < sum(e) <= 3]
        coeffs = rng.normal(0.0, 0.05, len(exps))
        dicts.append({
            "name": f"m{m}",
            "parameters": {
                "max_isometric_force": 400.0 + 100.0 * m,
                "optimal_fiber_length": 0.08 + 0.01 * (m % 3),
                "tendon_slack_length": 0.2 + 0.02 * m,
                "pennation_angle_at_optimal": 0.1 * (m % 3),
                "_fitted_path": {
                    "L0": 0.45 + 0.01 * m, "coords": coords, "q0": list(rng.normal(0, 0.1, k)),
                    "exponents": [list(e) for e in exps], "coeffs": coeffs.tolist(), "ranges": {},
                },
            },
        })
    return dicts


def _states(act, n_samples, seed):
    rng = np.random.default_rng(seed)
    n = act.n_actuators
    shape = (n_samples,) if n_samples else ()
    q = rng.uniform(-0.4, 0.4, shape + (len(JOINTS),))
    block = np.zeros(shape + (act.get_n_states(),))
    block[..., np.asarray(act.idx["Lce"])] = rng.uniform(0.7, 1.3, shape + (n,))
    block[..., np.asarray(act.idx["a"])] = rng.uniform(0.0, 1.0, shape + (n,))
    return SimpleNamespace(q=jnp.asarray(q), actuator_model=jnp.asarray(block))


def _torque_and_jacobian(act, states, states_prev, h):
    prev = None if states_prev is None else states_prev.actuator_model

    def f(q, block):
        s = SimpleNamespace(q=q, actuator_model=block)
        p = None if prev is None else SimpleNamespace(q=q, actuator_model=prev)
        return act.forward(s, None, None, states_prev=p, h=h)

    args = (states.q, states.actuator_model)
    return f(*args), jax.jacobian(f, argnums=(0, 1))(*args)


@pytest.mark.parametrize("cls", [Thelen2003, DeGroote2016])   # Millard2012 needs OpenSim-sampled curves
@pytest.mark.parametrize("n_samples", [0, 3])          # single node, batched nodes
@pytest.mark.parametrize("with_prev", [False, True])   # no predecessor, periodic wrap
def test_fast_jacobian_matches_autodiff(monkeypatch, cls, n_samples, with_prev):
    act = cls(_muscle_dicts(), JOINTS)
    states = _states(act, n_samples, seed=1)
    prev = _states(act, n_samples, seed=2) if with_prev else None
    h = 0.02 if with_prev else None

    monkeypatch.setattr(Millard2012, "fast_torque_jacobian", False)
    ref_out, ref_jac = _torque_and_jacobian(act, states, prev, h)
    monkeypatch.setattr(Millard2012, "fast_torque_jacobian", True)
    out, jac = _torque_and_jacobian(act, states, prev, h)

    np.testing.assert_allclose(out, ref_out, rtol=1e-10, atol=1e-10)
    for got, want in zip(jac, ref_jac):
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-8)
        assert np.all(np.isfinite(got))


def test_environment_variable_switches_it_on(monkeypatch):
    act = Thelen2003(_muscle_dicts(n=2), JOINTS)
    monkeypatch.setattr(Millard2012, "fast_torque_jacobian", None)
    monkeypatch.delenv("BIOSYM_FAST_MUSCLE_JACOBIAN", raising=False)
    assert act._fast_torque_enabled()                                  # on by default
    monkeypatch.setenv("BIOSYM_FAST_MUSCLE_JACOBIAN", "0")
    assert not act._fast_torque_enabled()
    monkeypatch.setenv("BIOSYM_FAST_MUSCLE_JACOBIAN", "1")
    assert act._fast_torque_enabled()
    monkeypatch.setattr(Millard2012, "fast_torque_jacobian", False)   # an explicit value wins
    assert not act._fast_torque_enabled()


@pytest.mark.slow
def test_real_gait3d_model_matches_autodiff(monkeypatch):
    """The 92 fitted Thelen muscles of gait3d_pelvis213 (cached after the first fit)."""
    from biosym.model.model import load_model

    model = load_model("tests/models/gait3d_pelvis213.osim", compile_eom=False, fit_muscle_paths=True)
    members = getattr(model.actuator_model, "models", [model.actuator_model])
    act = next(m for m in members if hasattr(m, "muscle_equations"))
    rng = np.random.default_rng(3)
    joints = act._joint_names
    n = act.n_actuators
    q = rng.uniform(-0.3, 0.3, (4, len(joints)))
    block = np.zeros((4, act.get_n_states()))
    block[:, np.asarray(act.idx["Lce"])] = rng.uniform(0.8, 1.2, (4, n))
    block[:, np.asarray(act.idx["a"])] = rng.uniform(0, 1, (4, n))
    states = SimpleNamespace(q=jnp.asarray(q), actuator_model=jnp.asarray(block))
    consts = model.default_constants

    def run(flag):
        monkeypatch.setattr(Millard2012, "fast_torque_jacobian", flag)

        def f(qq, bb):
            return act.forward(SimpleNamespace(q=qq, actuator_model=bb), consts, model)

        return f(states.q, states.actuator_model), jax.jacobian(f, argnums=(0, 1))(states.q, states.actuator_model)

    (ref_out, ref_jac), (out, jac) = run(False), run(True)
    np.testing.assert_allclose(out, ref_out, rtol=1e-9, atol=1e-9)
    for got, want in zip(jac, ref_jac):
        np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-7)
