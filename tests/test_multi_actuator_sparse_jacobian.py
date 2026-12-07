"""Sparse MultiActuator Jacobian against the dense autodiff reference, on the real SIPP model.

Needs the SIPP bundle of the 3d_simulations project (not part of this repository) and
takes a couple of minutes (model load, small periodic half-cycle problem), so it is
skipped when the bundle is missing and marked slow.
"""

import os
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[2] / "biosym_projects" / "3d_simulations"
CONFIG = PROJECT / "results" / "_small_walking.yaml"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not CONFIG.exists(), reason="needs the 3d_simulations project and its small walking config"),
]


def test_sparse_matches_dense_reference():
    import jax

    jax.config.update("jax_enable_x64", True)
    from biosym.ocp import collocation

    cwd = os.getcwd()
    os.chdir(PROJECT)
    try:
        ocp = collocation.Collocation(str(CONFIG))
        m, st = ocp.model, ocp.settings
        rng = np.random.default_rng(0)
        states = ocp.initial_guess_states
        states = states.replace(
            q=states.q + 0.01 * rng.standard_normal(states.q.shape),
            actuator_model=states.actuator_model + 0.01 * rng.standard_normal(states.actuator_model.shape),
        )
        am = m.actuator_model
        r, c, d = am.jacobian((states, ocp.initial_guess_globals), m.default_constants, m, st)
        assert len(d) == am.get_nnz(m, st)
        r2, c2, d2 = am._jacobian_dense_reference((states, ocp.initial_guess_globals), m.default_constants, m, st)
        shape = (am.get_n_constraints(m, st), st["nnodes_dur"] * m.opt_states.size() + 1)
        a, b = np.zeros(shape), np.zeros(shape)
        np.add.at(a, (np.asarray(r), np.asarray(c)), np.asarray(d))
        np.add.at(b, (np.asarray(r2), np.asarray(c2)), np.asarray(d2))
        assert np.abs(a - b).max() < 1e-9 * max(1.0, np.abs(b).max())
    finally:
        os.chdir(cwd)
