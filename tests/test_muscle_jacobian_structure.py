"""
The structured muscle force-equilibrium Jacobian must agree with autodiff.

`Hill2d._structured_equilibrium_blocks` builds the equilibrium block from four
forward-mode JVPs plus the moment arm, instead of one reverse pass per muscle.
That is a hand-derived derivative, so it can silently drift from the constraint
it differentiates -- a wrong entry would not raise, it would just steer IPOPT
slightly wrong. These tests pin it against `jax.jacobian` of the same constraint.

Two things are checked, and the second exists because the first alone would have
passed while missing a real defect:

  * the emitted (rows, cols, data) match the autodiff path, and the data length
    equals `get_nnz()`. That equality is biosym's own invariant, not a cyipopt
    requirement -- `get_nnz` sizes the per-constraint slice in
    `confun.evaluate_jacobian`, and IPOPT is handed whatever
    `problem.jacobianstructure` detects by sampling. A narrower `get_nnz` is
    better; a smaller one than the emitted length is a bug;
  * the comparison runs at a state where `Lce_dot != 0`. The natural test state
    (a standing pose repeated across nodes) has `Lce_curr == Lce_prev`, so the
    `dur`-column derivative is identically zero on *both* sides and would
    "match" without being exercised.

A third test used to live here: that the structured path produced no NaN where
autodiff did, at a witness state with large tendon strain. It is gone because
the defect it detected is **fixed at source** -- `thelen2003.tendon_force` now
clamps its overflowing branch, so neither AD mode produces NaN and the test's own
reproduction assertion could no longer fire. The property is now checked directly
and far more cheaply in
`test_thelen2003_against_opensim.py::test_tendon_force_is_finite_and_differentiable_at_extreme_strain`.
"""

import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from biosym.model.actuators.actuator_models.hill2d import Hill2d  # noqa: E402

# The structured path only engages for actuator models that can evaluate their
# curves from a supplied muscle-tendon length (Millard2012/Thelen2003), and the
# only such model to hand is gait3d_pelvis213 with its OpenSim path fit. That
# lives in the companion 3d_simulations project rather than here, because the fit
# needs the `opensim` package and ~3 minutes on a cold model cache.
#
# So this is an integration test that skips when the project is absent. That is a
# real weakness -- it means CI without that checkout gets no protection -- and the
# fix is a self-contained fixture that synthesises a few muscles with made-up
# `_fitted_path` polynomials. Worth doing; not done here.
_PROJECT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "biosym_projects", "3d_simulations")
_CONFIG = os.path.join(_PROJECT, "configs", "walking3d_muscle.yaml")


@pytest.fixture(scope="module")
def ocp():
    if not os.path.exists(_CONFIG):
        pytest.skip(f"needs the 3d_simulations project at {_PROJECT}")
    pytest.importorskip("opensim")
    from biosym.ocp import collocation

    cwd = os.getcwd()
    os.chdir(_PROJECT)
    try:
        problem = collocation.Collocation(
            os.path.relpath(_CONFIG, _PROJECT))
    finally:
        os.chdir(cwd)
    if not hasattr(problem.model.actuator_model, "_muscle_equations_from_length"):
        pytest.skip("actuator model does not use the structured path")
    return problem


def _jacobian(ocp, states, structured):
    """The actuator block, with the structured path forced on or off.

    `jax.clear_caches()` matters: without it JAX reuses the trace from the other
    setting and both legs silently run the same code, which looks like a perfect
    match and tests nothing.
    """
    original = Hill2d._structured_equilibrium_blocks
    if not structured:
        Hill2d._structured_equilibrium_blocks = lambda *a, **k: None
    try:
        jax.clear_caches()
        act = ocp.model.actuator_model
        out = act.jacobian((states, ocp.initial_guess_globals),
                           ocp.model.default_constants, ocp.model, ocp.settings)
        return tuple(np.asarray(x) for x in out)
    finally:
        Hill2d._structured_equilibrium_blocks = original
        jax.clear_caches()


def _perturbed(ocp, seed=0):
    """A state giving every node its own fibre length, so Lce_dot != 0."""
    rng = np.random.default_rng(seed)
    base = ocp.initial_guess_states
    act = ocp.model.actuator_model
    am = np.asarray(base.actuator_model).copy()
    lce, a = act.idx["Lce"], act.idx["a"]
    am[:, lce] += rng.uniform(-0.05, 0.05, am[:, lce].shape)
    am[:, a] = np.clip(am[:, a] + rng.uniform(-0.2, 0.2, am[:, a].shape), 0.0, 1.0)
    q = np.asarray(base.q) + rng.uniform(-0.2, 0.2, np.asarray(base.q).shape)
    return base.replace(actuator_model=jnp.asarray(am), q=jnp.asarray(q))


@pytest.mark.parametrize("state_name", ["initial_guess", "perturbed"])
def test_structured_matches_autodiff(ocp, state_name):
    states = ocp.initial_guess_states if state_name == "initial_guess" else _perturbed(ocp)
    rows_s, cols_s, data_s = _jacobian(ocp, states, structured=True)
    rows_a, cols_a, data_a = _jacobian(ocp, states, structured=False)

    assert np.array_equal(rows_s, rows_a), "row indices changed"
    assert np.array_equal(cols_s, cols_a), "column indices changed"

    declared = ocp.model.actuator_model.get_nnz(ocp.model, ocp.settings)
    assert len(data_s) == declared, (
        f"emitted {len(data_s)} entries against a declared get_nnz() of {declared}; "
        "confun.evaluate_jacobian writes this block into a slice of exactly that size")

    # Both paths should now be finite everywhere -- `tendon_force`'s overflowing
    # branch is clamped. The mask stays because a *new* non-finite entry should
    # fail the assertion below on its merits rather than turning every comparison
    # into NaN != NaN, which reports nothing about where the defect is.
    finite = np.isfinite(data_a) & np.isfinite(data_s)
    assert finite.all(), (
        f"{(~finite).sum()} non-finite Jacobian entries -- the muscle curves are "
        "supposed to be bounded in both AD modes")
    peak = max(np.abs(data_a[finite]).max(), 1e-30)
    worst = np.abs(data_s[finite] - data_a[finite]).max()
    assert worst / peak < 1e-10, f"relative difference {worst / peak:.3e}"


def test_dur_column_is_actually_exercised(ocp):
    """Guard the guard: the perturbed state must give a nonzero dur derivative.

    If this ever becomes zero, `test_structured_matches_autodiff` still passes on
    the perturbed state while testing nothing about the dur column.
    """
    states = _perturbed(ocp)
    act = ocp.model.actuator_model
    nnodes = ocp.settings["nnodes"]
    lce = np.asarray(states.actuator_model)[:nnodes, act.idx["Lce"]]
    assert np.abs(np.diff(lce, axis=0)).max() > 1e-6, (
        "every node has the same fibre length, so Lce_dot == 0 and the dur "
        "derivative is trivially zero on both sides")
