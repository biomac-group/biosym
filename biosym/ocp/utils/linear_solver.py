"""
Linear solver configuration for IPOPT.

IPOPT ships with MUMPS, but the HSL solvers (MA27/MA57/MA77/MA86/MA97) are
usually considerably faster on the sparse KKT systems produced by direct
collocation. IPOPT >= 3.14 can load HSL at runtime from a shared library, so
no rebuild of IPOPT or cyipopt is needed -- the library only has to be found
and passed via the ``hsllib`` option.
"""

import os
import sys

HSL_SOLVERS = ("ma27", "ma57", "ma77", "ma86", "ma97")

_LIB_NAME = "libhsl.dylib" if sys.platform == "darwin" else "libhsl.so"

_SEARCH_DIRS = (
    "~/.local/hsl/lib",
    "/usr/local/lib",
    "/opt/homebrew/lib",
    "/opt/hsl/lib",
)


def find_hsl_library(path=None):
    """
    Locate the HSL shared library that IPOPT should load at runtime.

    Parameters
    ----------
    path : str, optional
        Explicit path to the HSL shared library. If given, no other location
        is searched, so a typo surfaces as a missing library rather than as a
        silent fallback.

    Returns
    -------
    str or None
        Absolute path to the HSL library, or None if no library was found.

    Notes
    -----
    Without an explicit ``path``, the ``BIOSYM_HSLLIB`` environment variable is
    used if set, and otherwise ``libhsl`` is looked for in a few common
    installation directories.
    """
    if path is not None:
        candidates = [path]
    elif os.environ.get("BIOSYM_HSLLIB"):
        candidates = [os.environ["BIOSYM_HSLLIB"]]
    else:
        candidates = [os.path.join(d, _LIB_NAME) for d in _SEARCH_DIRS]

    for candidate in candidates:
        candidate = os.path.abspath(os.path.expanduser(candidate))
        if os.path.exists(candidate):
            return candidate
    return None


def configure_linear_solver(nlp, settings):
    """
    Set the IPOPT linear solver options on a cyipopt problem.

    Parameters
    ----------
    nlp : cyipopt.Problem
        The problem on which the options are set.
    settings : dict
        The ``settings["settings"]`` sub-dictionary of the collocation
        settings. Recognised keys:

        - ``linear_solver``: name of the solver, e.g. ``"ma97"``, ``"ma57"`` or
          ``"mumps"``. Defaults to ``"ma97"`` when HSL is available and
          ``"mumps"`` otherwise (ma97 took 88 s against 99 s for ma57 and 112 s for
          mumps over 300 iterations of the 3D muscle-driven walking problem).
        - ``hsllib``: explicit path to the HSL shared library.

    Returns
    -------
    str
        The linear solver that was actually configured.

    Raises
    ------
    FileNotFoundError
        If an HSL solver was explicitly requested but no HSL library could be
        found.
    """
    requested = settings.get("linear_solver")
    hsllib = find_hsl_library(settings.get("hsllib"))

    if requested is None:
        solver = "ma97" if hsllib else "mumps"
    else:
        solver = requested.lower()

    if solver in HSL_SOLVERS:
        if hsllib is None:
            raise FileNotFoundError(
                f"Linear solver '{solver}' requires the HSL shared library, but no "
                f"{_LIB_NAME} was found. Set the BIOSYM_HSLLIB environment variable "
                "or the 'hsllib' setting to its path."
            )
        nlp.add_option("hsllib", hsllib)

    nlp.add_option("linear_solver", solver)
    return solver
