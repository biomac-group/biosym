"""Fast tests of the prior-based initial guess with stub models (no model build)."""
import dataclasses
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from biosym.ocp.utils import prior_guess as pg
from biosym.utils import state_prior


@dataclasses.dataclass
class _State:
    q: object
    qd: object
    actuator_model: object
    gc_model: object

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


class _Muscles:
    """Three muscles whose force residual falls linearly with the fibre length and vanishes at ``ROOTS``."""
    ROOTS = np.array([0.8, 1.0, 1.4])
    n_actuators = 3
    idx = {"Lce": np.array([0, 1, 2]), "a": np.array([3, 4, 5]), "e": np.array([6, 7, 8])}
    muscle_constants = {"fmax": np.array([100.0, 200.0, 300.0])}

    def muscle_equations(self, state, u, constants, model):
        lce = state.actuator_model[:3]
        fmax = jnp.asarray(self.muscle_constants["fmax"])
        return jnp.zeros(3), fmax * (jnp.asarray(self.ROOTS) - lce), jnp.zeros(3)


def _model(names):
    template = _State(q=jnp.zeros(len(names)), qd=jnp.zeros(len(names)), actuator_model=jnp.zeros(9), gc_model=jnp.zeros((1, 2)))
    return SimpleNamespace(coordinates=SimpleNamespace(names=["q_" + n for n in names], n=len(names)),
                           default_states=template, default_constants=None, actuator_model=_Muscles())


def test_pelvis_height_bisection():
    q = np.zeros(4)
    height, force = pg.solve_pelvis_height(lambda q: 2.0 - q[1], q, 1, target=1.0)
    assert abs(height - 1.0) < 1e-5 and abs(force - 1.0) < 1e-5


def test_equilibrium_finds_fibre_lengths():
    block, residual, lce = pg.equilibrate_muscles(_model(["a", "b"]), np.zeros(2))
    assert np.allclose(lce, _Muscles.ROOTS, atol=1e-6) and residual < 1e-6
    assert np.allclose(block[3:], pg.SEED_ACTIVATION)       # activation and excitation seeded


def test_pose_on_prior_respects_bounds_and_leaves_pelvis():
    prior = state_prior.load_state_prior()
    names = ["pelvis_ty"] + prior["coord_names"]
    model = _model(names)
    lo, hi = -np.ones(len(names)), np.ones(len(names))
    out = pg.optimise_pose_on_prior(model, lo, hi, np.random.default_rng(0), maxiter=3, prior=prior)
    assert out["q"].shape == (len(names),) and out["q"][0] == 0.0
    assert np.all(out["q"] >= -1) and np.all(out["q"] <= 1)
    assert out["force"].shape == (4,) and np.isfinite(out["nll_end"])


def test_make_prior_guess_assembles_states(monkeypatch):
    names = ["pelvis_ty", "hip"]
    model = _model(names)
    monkeypatch.setattr(pg, "optimise_pose_on_prior", lambda m, lo, hi, rng, coordinate_map=None: {
        "q": np.array([0.0, 0.1]), "force": np.ones(4), "nll_start": 2.0, "nll_end": 1.0})
    monkeypatch.setattr(pg, "vertical_force_function", lambda m: (lambda q: 2.0 - q[0]))
    bounds = SimpleNamespace(q=np.array([[0.0, -1.0]]), actuator_model=np.zeros((1, 9)))
    upper = SimpleNamespace(q=np.array([[2.0, 1.0]]), actuator_model=np.ones((1, 9)) * 3)
    out = pg.make_prior_guess(model, {"bounds": {"min": bounds, "max": upper}}, _State(
        q=jnp.zeros((1, 2)), qd=jnp.zeros((1, 2)), actuator_model=jnp.zeros((1, 9)), gc_model=jnp.zeros((1, 2))),
        seed=0, verbose=False)
    assert abs(out["height"] - 1.0) < 1e-5
    assert np.allclose(np.asarray(out["states"].q), [[out["height"], 0.1]])
    assert np.allclose(np.asarray(out["states"].qd), 0.0)
    assert np.allclose(np.asarray(out["states"].actuator_model)[0, :3], _Muscles.ROOTS, atol=1e-6)
