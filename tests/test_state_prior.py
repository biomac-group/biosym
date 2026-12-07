"""Regression of the JAX state prior against the original PyTorch pipeline.

Reference values come from ``scripts/export_state_prior.py`` (PyTorch, float32).
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biosym.utils import state_prior as sp

REF = Path(__file__).parent / "data" / "state_prior_reference.npz"
KEEP27 = [i for i in range(27) if i not in (5, 6, 12, 13)]


@pytest.fixture(scope="module")
def ref():
    return dict(np.load(REF))


@pytest.fixture(scope="module")
def prior():
    return sp.load_state_prior()


def _features(ref, prior):
    # The reference stores raw 27-dim vectors; the prior takes the 23 it uses
    # and the knee positions within them.
    knee = [prior["coord_names"].index(n) for n in prior["knee_names"]]
    q = ref["q27"][:, KEEP27]
    qd = ref["qd27"][:, KEEP27]
    grf = ref["grf6"]
    return q, qd, grf[:, :3], grf[:, 3:], knee


def test_provenance(prior):
    meta = prior["meta"]
    assert len(meta["sha256_checkpoint"]) == 64 and len(meta["sha256_scaler"]) == 64
    assert meta["sha256_checkpoint"].startswith("2e8cb38d")
    assert len(prior["coord_names"]) == 23


def test_features_match_reference(ref, prior):
    q, qd, gr, gl, knee = _features(ref, prior)
    # The reference mirrors the knee sign itself, so reverse that first: it stores
    # the input in the OpenSim convention.
    f = sp.features_from_state(jnp.asarray(q), jnp.asarray(qd), jnp.asarray(gr), jnp.asarray(gl), knee)
    np.testing.assert_allclose(np.asarray(f), ref["features"], rtol=1e-5, atol=1e-6)


def test_network_matches_reference(ref, prior):
    mean, scale = prior["params"]["scaler_mean"], prior["params"]["scaler_scale"]
    xs = (ref["features"] - mean) / scale
    mu, var = sp.prior_forward(jnp.asarray(xs), prior["params"], prior["meta"])
    np.testing.assert_allclose(np.asarray(mu), ref["mu_out"], rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(np.asarray(var), ref["var_out"], rtol=2e-4, atol=2e-4)


def test_nll_matches_reference(ref, prior):
    q, qd, gr, gl, knee = _features(ref, prior)

    def batch_nll(q, qd, gr, gl):
        f = sp.features_from_state(q, qd, gr, gl, knee)
        return jnp.mean(sp.nll_per_node(f, prior["params"], prior["meta"]))

    args = tuple(jnp.asarray(a) for a in (q, qd, gr, gl))
    f = sp.features_from_state(*args, knee)
    rows = sp.nll_per_node(f, prior["params"], prior["meta"])
    # atol: a row near zero (3e-4) differs by 6e-7 between ARM (macOS) and x86 (CI runner).
    np.testing.assert_allclose(np.asarray(rows), ref["nll_rows"], rtol=2e-4, atol=1e-5)
    np.testing.assert_allclose(float(batch_nll(*args)), float(ref["nll_batch"]), rtol=2e-4)


def test_gradient_matches_reference(ref, prior):
    q, qd, gr, gl, knee = _features(ref, prior)

    def batch_nll(q, qd, gr, gl):
        f = sp.features_from_state(q, qd, gr, gl, knee)
        return jnp.mean(sp.nll_per_node(f, prior["params"], prior["meta"]))

    gq, gqd, ggr, ggl = jax.grad(batch_nll, argnums=(0, 1, 2, 3))(*(jnp.asarray(a) for a in (q, qd, gr, gl)))
    np.testing.assert_allclose(np.asarray(gq), ref["grad_q27"][:, KEEP27], rtol=2e-3, atol=2e-5)
    np.testing.assert_allclose(np.asarray(gqd), ref["grad_qd27"][:, KEEP27], rtol=2e-3, atol=2e-5)
    g6 = np.concatenate([np.asarray(ggr), np.asarray(ggl)], axis=1)
    np.testing.assert_allclose(g6, ref["grad_grf6"], rtol=2e-3, atol=2e-5)
    # subtalar / mtp inputs must not matter
    np.testing.assert_array_equal(ref["grad_q27"][:, [5, 6, 12, 13]], 0.0)


def test_objective_requires_prior_coordinates():
    """The objective resolves coordinates by name; a model lacking them fails loudly."""
    from biosym.objectives import state_prior_term

    class _Names:
        names = ["q_pelvis_tx"]

    class _M:
        coordinates = _Names()

    with pytest.raises(ValueError, match="lacks prior coordinates"):
        state_prior_term.Objective(_M(), {"nnodes": 2})


def test_real_gait_iterate_matches_original_wrapper():
    """Value and gradient on a real gait iterate, against the original ``vaemodel.reconstruct`` (PyTorch).

    The input is the final iterate of a BioMAC-Sim-Toolbox half-cycle walking solve (SIPP model, 12 contact points) in
    the raw layout of ``vaeReconstructionTerm.m``: 27 + 27 non-pelvis coordinates and velocities, then Fx/Fy/Fz of
    the 6 contact points of the right and of the left foot, then 33 joint-moment columns the 50-feature prior ignores.
    The reference value and gradient were computed on the workstation with the original wrapper.
    """
    data = np.load(Path(__file__).parent / "data" / "state_prior_gait_reference.npz")
    prior = sp.load_state_prior()
    keep = KEEP27
    knee = [prior["coord_names"].index(n) for n in prior["knee_names"]]

    def objective(raw):
        f = raw[:, 54:90]
        right = jnp.stack([f[:, 0:6].sum(1), f[:, 6:12].sum(1), f[:, 12:18].sum(1)], axis=1)
        left = jnp.stack([f[:, 18:24].sum(1), f[:, 24:30].sum(1), f[:, 30:36].sum(1)], axis=1)
        feats = sp.features_from_state(raw[:, :27][:, keep], raw[:, 27:54][:, keep], right, left, knee)
        return jnp.mean(sp.nll_per_node(feats, prior["params"], prior["meta"]))

    value, grad = jax.value_and_grad(objective)(jnp.asarray(data["raw123"]))
    np.testing.assert_allclose(float(value), float(data["nll_torch"]), rtol=1e-5)
    scale = np.abs(data["grad_torch"]).max()
    np.testing.assert_allclose(np.asarray(grad), data["grad_torch"], atol=1e-4 * scale)
