import jax.numpy as jnp

from biosym.objectives import heelstrike_variance_term as hv

INFO = {"force_threshold": 0.05, "std_limit": 0.03}


def test_single_touchdown_is_free_and_double_touchdown_is_penalised():
    x = jnp.concatenate([jnp.full(10, 0.0), jnp.full(10, 0.5)])
    one = jnp.concatenate([jnp.ones(10), jnp.zeros(10)])       # loaded at one place only
    two = jnp.ones(20)                                          # loaded at two places 0.5 m apart
    assert float(hv._std_penalty(one, x, INFO)) < 1e-8
    assert float(hv._std_penalty(two, x, INFO)) > 0.01
