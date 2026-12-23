"""cot_term's epsilon_work reaches the Bhargava rate; without it the work is smoothed with epsilon, as before."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives import cot_term
from tests.test_cot_term_inputs import _Member, _States

jax.config.update("jax_enable_x64", True)


def _cot(extra):
    rng = np.random.default_rng(0)
    n, eps = 6, 1e-3
    lce, act = rng.uniform(0.7, 1.3, (n, 2)), rng.uniform(0.0, 3.0, (n, 2))
    states = _States(jnp.asarray(np.concatenate([lce, act, np.zeros((n, 2))], axis=1)))
    glob = SimpleNamespace(dur=jnp.array([0.6]), speed=jnp.array([1.3]))
    consts = SimpleNamespace(actuator_model=jnp.zeros(0), replace=lambda actuator_model: SimpleNamespace(actuator_model=actuator_model))
    info = {"n_nodes": n, "s_slice": (0, 6), "c_slice": (0, 0), "mass": 70.0, "gravity": 9.81, "epsilon": eps, "exponent": "log",
            "metabolic_model": "bhargavaact", "lengthening_heat": True, "rigid_tendon": False, **extra}
    mc = (jnp.array([800.0, 1500.0]), jnp.array([0.1, 0.2]), jnp.array([0.7, 0.7]), jnp.array([0.5, 0.4]),
          jnp.array([0.4, 0.0]), jnp.array([True, False]), None)
    return float(cot_term.objfun(states, glob, SimpleNamespace(), {"constants": consts}, info, _Member(), mc,
                                 (np.array([0, 1]), np.array([2, 3]), None)))


def test_epsilon_work_default_and_override():
    default = _cot({})
    assert _cot({"epsilon_work": 1e-3}) == default           # explicit epsilon_work = epsilon: unchanged
    assert abs(_cot({"epsilon_work": 1.0}) - default) > 1e-6  # 1 W changes the cost
