"""cot_term feeds the Bhargava function the toolbox's quantities (s, sdot, forceCE) at each interval's end node."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from biosym.model.actuators import metabolics
from biosym.objectives import cot_term, metabolic_cost_term

jax.config.update("jax_enable_x64", True)


class _States:
    """Minimal stand-in: slicing and replace(actuator_model=...)."""

    def __init__(self, actuator_model):
        self.actuator_model = actuator_model

    def __getitem__(self, item):
        return _States(self.actuator_model[item])

    def replace(self, actuator_model):
        return _States(actuator_model)


class _Member:
    """F_ce = Fmax * (a * f(Lce) * g(Lce_dot) + 1e-3 * Lce_dot) * cos(alpha), the biosym Thelen layout."""

    def muscle_equations(self, st, lce_dot, consts, model):
        lce = st.actuator_model[:, 0:2]
        a = st.actuator_model[:, 2:4]
        fmax = jnp.array([800.0, 1500.0])
        sin_alpha = jnp.array([0.4, 0.0]) / jnp.maximum(lce, 0.2)
        cos_alpha = jnp.sqrt(1 - sin_alpha**2)
        f = a * jnp.exp(-((lce - 1) ** 2) / 0.5) * (1 + 0.2 * lce_dot) + 1e-3 * lce_dot
        return (fmax * f * cos_alpha).T, None, None


def test_inputs_are_the_toolbox_ones():
    rng = np.random.default_rng(0)
    n, dur, eps, mass = 6, 0.6, 1e-3, 70.0
    lce = rng.uniform(0.7, 1.3, (n, 2))
    act = rng.uniform(0.0, 3.0, (n, 2))
    sin_a0 = np.array([np.sin(0.43), 0.0])                  # first muscle pennated, second not
    penn = np.array([True, False])
    fmax, lopt, width, ft = np.array([800.0, 1500.0]), np.array([0.1, 0.2]), np.array([0.7, 0.7]), np.array([0.5, 0.4])
    states = _States(jnp.asarray(np.concatenate([lce, act, np.zeros((n, 2))], axis=1)))
    glob = SimpleNamespace(dur=jnp.array([dur]), speed=jnp.array([1.3]))
    consts = SimpleNamespace(actuator_model=jnp.zeros(0), replace=lambda actuator_model: SimpleNamespace(actuator_model=actuator_model))
    info = {"n_nodes": n, "s_slice": (0, 6), "c_slice": (0, 0), "mass": mass, "gravity": 9.81, "epsilon": eps, "exponent": "log",
            "metabolic_model": "bhargavaact", "lengthening_heat": True, "rigid_tendon": False}

    # The pennated muscle's alpha0 is 0.43 rad but the stub member uses sin(alpha0) = 0.4: keep them equal.
    sin_a0 = np.array([0.4, 0.0])
    got = cot_term.objfun(
        states, glob, SimpleNamespace(), {"constants": consts}, info, _Member(),
        (jnp.asarray(fmax), jnp.asarray(lopt), jnp.asarray(width), jnp.asarray(ft), jnp.asarray(sin_a0), jnp.asarray(penn), None),
        (np.array([0, 1]), np.array([2, 3]), None),
    )

    # Independent computation: the toolbox's quantities, state at the end of the interval (backward Euler).
    h = dur / (n - 1)
    s = np.where(penn, np.sqrt(np.maximum(lce**2 - sin_a0**2, 0)), lce)
    sdot = (s[1:] - s[:-1]) / h
    cosp = np.where(penn, s[1:] / lce[1:], 1.0)
    lcedot = sdot * cosp
    f1 = np.exp(-((lce[1:] - 1) ** 2) / 0.5)
    cosa = np.sqrt(1 - (sin_a0 / np.maximum(lce[1:], 0.2)) ** 2)
    force_ce = fmax * (act[1:] * f1 * (1 + 0.2 * lcedot) * cosp + 1e-3 * sdot)   # a F1 F2 cos(alpha) + 0.001 sdot
    edot = np.asarray(metabolics.bhargava_act_rate(force_ce, act[1:], s[1:], sdot, fmax, lopt, ft, width, eps))
    rate = edot.mean(0).sum() / mass
    expected = np.log((rate + 1) / 1.3 / 9.81)
    np.testing.assert_allclose(float(got), expected, rtol=1e-10)

    # metabolic_cost_term is gravity times the plain cost of transport: (rate + 1 W/kg) / speed in J/(kg m)
    cost = metabolic_cost_term.objfun(
        states, glob, model=SimpleNamespace(), settings={"constants": consts}, info={**info, "exponent": 1.0}, member=_Member(),
        mc=(jnp.asarray(fmax), jnp.asarray(lopt), jnp.asarray(width), jnp.asarray(ft), jnp.asarray(sin_a0), jnp.asarray(penn), None),
        idx=(np.array([0, 1]), np.array([2, 3]), None),
    )
    np.testing.assert_allclose(float(cost), (rate + 1) / 1.3, rtol=1e-10)
