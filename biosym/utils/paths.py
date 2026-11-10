"""Locations inside a biosym checkout."""
from pathlib import Path


def find_repo_root(start=None):
    """
    Find the root folder of the biosym checkout.

    Walks up from ``start`` (default: this file) until a folder holding ``pyproject.toml`` and the ``biosym`` package is
    found.

    Parameters
    ----------
    start : str or pathlib.Path, optional
        Folder or file to start the search at.

    Returns
    -------
    str
        Absolute path of the repository root.
    """
    here = Path(start if start is not None else __file__).resolve()
    for folder in [here, *here.parents]:
        if (folder / "pyproject.toml").exists() and (folder / "biosym").is_dir():
            return str(folder)
    raise FileNotFoundError(f"No biosym checkout found above {here}")
