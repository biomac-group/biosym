"""The slow-twitch activation term of bhargava_act_rate is the toolbox's: sin(pi/2 min(a, 1)) + max(a - 1, 0)^2."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biosym.model.actuators import metabolics

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("act", [0.0, 0.25, 0.5, 0.8, 1.5, 2.0, 4.0])
def test_slow_twitch_term_is_the_toolbox_term(act):
    """An all-slow muscle at rest (force 0, velocity 0, l_ce = 1): rate = mmass (phi A_S + M_S) u_s."""
    fmax, lopt = 1000.0, 0.1
    rate = metabolics.bhargava_act_rate(
        jnp.asarray(0.0), jnp.asarray(act), jnp.asarray(1.0), jnp.asarray(0.0),
        jnp.asarray(fmax), jnp.asarray(lopt), jnp.asarray(0.0), jnp.asarray(0.56), 1e-12,
    )
    mmass = fmax / metabolics.SIGMA * lopt * metabolics.RHO
    u_s = float(rate) / (mmass * (metabolics.PHI * metabolics.A_S + metabolics.M_S))
    expected = np.sin(np.pi / 2 * min(act, 1.0)) + max(act - 1.0, 0.0) ** 2
    # the smooth maximum (width ACTIVATION_SMOOTHING) moves the term by at most 2e-4 away from a = 1
    np.testing.assert_allclose(u_s, expected, atol=2e-4)


def _rate(act, epsilon_work, epsilon=1e-12, v_ce=0.0, f_ce=0.0, ft=0.0, **kw):
    return metabolics.bhargava_act_rate(
        jnp.asarray(f_ce), jnp.asarray(act), jnp.asarray(1.0), jnp.asarray(v_ce), jnp.asarray(1000.0), jnp.asarray(0.1),
        jnp.asarray(ft), jnp.asarray(0.56), epsilon, epsilon_work=epsilon_work, **kw,
    )


def test_epsilon_work_default_is_epsilon():
    rng = np.random.default_rng(1)
    for _ in range(20):
        act, v, f = rng.uniform(0, 2), rng.uniform(-2, 2), rng.uniform(0, 800)
        np.testing.assert_array_equal(_rate(act, None, 1e-3, v, f, 0.5), _rate(act, 1e-3, 1e-3, v, f, 0.5))


def test_epsilon_work_smooths_the_work_term_only():
    """At rest, w_bar = 0, so the work is eps_w / 2 and the lengthening credit is 0.157 eps_w / 2: the rate grows by (1 - 0.157) eps_w / 2."""
    for eps_w in (0.1, 1.0):
        delta = float(_rate(0.5, eps_w)) - float(_rate(0.5, 1e-12))
        np.testing.assert_allclose(delta, (1 - 0.157) * eps_w / 2, rtol=1e-6)
