"""The model cache is separate for every JAX version: the pickled functions contain code of the JAX that built them."""

import jax

from biosym.model.model import load_model


def test_cache_is_not_shared_between_jax_versions(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BIOSYM_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("BIOSYM_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("BIOSYM_FORCE_REBUILD", raising=False)
    model_file = "tests/models/pendulum.xml"

    load_model(model_file)
    assert [f"_jax{jax.__version__}_" in f.name for f in tmp_path.glob("*.cpkl")] == [True]
    capsys.readouterr()
    load_model(model_file)
    assert "Loading model from cache" in capsys.readouterr().out        # same version: reused

    monkeypatch.setattr(jax, "__version__", "0.0.0")
    load_model(model_file)
    assert "Loading model from cache" not in capsys.readouterr().out    # other version: built again
    assert len(list(tmp_path.glob("*.cpkl"))) == 2
