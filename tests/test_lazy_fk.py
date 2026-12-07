"""The symbolic forward kinematics is built on the first read of `run["FK"]` and relatives."""

import cloudpickle
import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

pytest.importorskip("opensim")

from biosym.model import model as model_module  # noqa: E402
from tests.test_welded_joints import _build_model_xml, _random_states  # noqa: E402


@pytest.fixture(scope="module")
def osim_path(tmp_path_factory):
    return _build_model_xml(tmp_path_factory.mktemp("lazyfk") / "lazy.osim")


@pytest.fixture(scope="module")
def eager(osim_path):
    model = model_module.BiosymModel(osim_path, compile_eom=False)
    model.run["FK"]        # reading an FK entry builds the kinematics
    return model


def _lazy(osim_path):
    return model_module.BiosymModel(osim_path, compile_eom=False)


def _stored(model, key):
    """Whether `key` is in `run` without reading it through the lazy mapping."""
    return dict.__contains__(model.run, key)


def test_forward_kinematics_is_not_built_with_the_model(osim_path, eager):
    model = _lazy(osim_path)
    assert not model._fk_built
    assert not _stored(model, "FK") and not _stored(model, "FK_uncompiled")
    assert eager._fk_built and _stored(eager, "FK")
    assert model.positions == eager.positions


def test_dynamics_entries_do_not_trigger_the_build(osim_path):
    model = _lazy(osim_path)
    assert "rnea" in model.run
    assert not model._fk_built


@pytest.mark.parametrize("read", [lambda r: r["FK"], lambda r: "FK" in r, lambda r: r.get("FK_vis")])
def test_reading_forward_kinematics_builds_it(osim_path, read):
    model = _lazy(osim_path)
    read(model.run)
    assert model._fk_built and _stored(model, "FK")


def test_lazy_forward_kinematics_equals_the_eager_one(osim_path, eager):
    model = _lazy(osim_path)
    for seed in range(3):
        states = _random_states(eager, seed)
        for key in ("FK", "FK_vis", "FK_dot"):
            np.testing.assert_allclose(np.asarray(model.run[key](states, model.default_constants)),
                                       np.asarray(eager.run[key](states, eager.default_constants)),
                                       rtol=1e-12, atol=1e-12)


def test_cached_model_stays_lazy(osim_path, eager):
    model = cloudpickle.loads(cloudpickle.dumps(_lazy(osim_path)))
    assert not model._fk_built and not _stored(model, "FK")
    states = _random_states(eager, 0)
    np.testing.assert_allclose(np.asarray(model.run["FK"](states, model.default_constants)),
                               np.asarray(eager.run["FK"](states, eager.default_constants)), rtol=1e-12, atol=1e-12)
    assert model._fk_built


def test_model_pickled_after_the_build_keeps_its_kinematics(osim_path, eager):
    model = _lazy(osim_path)
    model.run["FK"]
    model = cloudpickle.loads(cloudpickle.dumps(model))
    assert model._fk_built
    states = _random_states(eager, 1)
    np.testing.assert_allclose(np.asarray(model.run["FK"](states, model.default_constants)),
                               np.asarray(eager.run["FK"](states, eager.default_constants)), rtol=1e-12, atol=1e-12)
