"""The root folder is found in a checkout and in the unpacked examples package."""
from pathlib import Path

import pytest

from biosym.utils.paths import find_repo_root


def test_finds_the_checkout():
    root = Path(find_repo_root())
    assert (root / "pyproject.toml").exists() and (root / "biosym").is_dir()


def test_finds_the_examples_package_from_the_working_directory(tmp_path, monkeypatch):
    (tmp_path / "examples").mkdir()
    (tmp_path / "docs" / "_models").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "examples")
    monkeypatch.setattr("biosym.utils.paths.__file__", str(tmp_path.parent / "site-packages" / "paths.py"))
    assert find_repo_root() == str(tmp_path.resolve())


def test_raises_outside_both(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        find_repo_root(tmp_path)
