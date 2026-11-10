"""Locations inside a biosym checkout or the unpacked examples package."""
from pathlib import Path


def _is_root(folder):
    """A checkout (``pyproject.toml`` and the ``biosym`` package) or the examples package (``examples`` and ``docs/_models``)."""
    checkout = (folder / "pyproject.toml").exists() and (folder / "biosym").is_dir()
    package = (folder / "examples").is_dir() and (folder / "docs" / "_models").is_dir()
    return checkout or package


def find_repo_root(start=None):
    """
    Find the root folder of the biosym checkout or of the unpacked examples package.

    Walks up from ``start`` (default: this file) until a checkout is found. If biosym is installed with pip, that fails,
    and the search continues upwards from the current working directory, where the examples package is found.

    Parameters
    ----------
    start : str or pathlib.Path, optional
        Folder or file to start the search at.

    Returns
    -------
    str
        Absolute path of the root folder.
    """
    here = Path(start if start is not None else __file__).resolve()
    starts = [here] if start is not None else [here, Path.cwd().resolve()]
    for origin in starts:
        for folder in [origin, *origin.parents]:
            if _is_root(folder):
                return str(folder)
    raise FileNotFoundError(f"No biosym checkout or examples package found above {', '.join(map(str, starts))}")
