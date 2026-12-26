"""cot_term's fast_twitch_by_muscle changes the named muscles on both sides and nothing else."""

import jax.numpy as jnp
import numpy as np
import pytest

from biosym.model.actuators import metabolics
from biosym.objectives.cot_term import _replace_fractions

NAMES = ["soleus_r", "med_gas_r", "soleus_l", "med_gas_l"]


def _table():
    return jnp.asarray(metabolics.fast_twitch_fractions(NAMES), dtype=float)


def test_named_muscle_changes_on_both_sides():
    got = _replace_fractions(_table(), NAMES, {"soleus": 0.27})
    np.testing.assert_allclose(got, [0.27, 0.45, 0.27, 0.45], rtol=1e-6)


def test_wrong_input_raises():
    with pytest.raises(KeyError, match="soleus_r"):
        _replace_fractions(_table(), NAMES, {"soleus_r": 0.27})     # names are given without the side
    with pytest.raises(ValueError, match="0, 1"):
        _replace_fractions(_table(), NAMES, {"soleus": 27})
