"""
Muscle data of `Gait3dMuscle` made from an OpenSim model, kept as a managed cache.

The `Gait3dMuscle` needs, per muscle, its contraction-dynamics parameters and a polynomial of its length in the coordinates
it crosses (the layout of the BioMAC-Sim-Toolbox's muscle table). Both can be derived from the ``.osim``:

* the parameters are read from the ``Thelen2003Muscle`` entries (``optimal_fiber_length``, ``pennation_angle_at_optimal``,
  ``KshapeActive``, ``max_isometric_force``, ``Flen``, ``tendon_slack_length``, ``activation_time_constant``,
  ``deactivation_time_constant``; ``max_contraction_velocity`` or, when absent, 10 optimal fibre lengths per second);
* the path is fitted as the toolbox does (`OsimParser._fit_one_muscle_path_toolbox`): stepwise regression of a polynomial of
  the crossed coordinates, total degree at most 4 and at most 40 terms, on the OpenSim moment arms sampled on a 6-point
  grid per coordinate over its range.

A model yaml selects the model with ``additional_parameters.actuators.muscle_model: gait3d``. Without ``muscle_data`` (or
with ``muscle_data: auto``) the data is a managed cache: it is made on the first build, stored under
``$BIOSYM_CACHE_DIR/muscle_data`` (default ``~/.biosym/muscle_data``) and reused as long as its inputs are unchanged.
``muscle_data: file.npz`` names the file instead: used as it is when it exists (for example the toolbox's own), and made
there when it does not.

The fit ranges are the ones the yaml dictates: ``passive_lower`` / ``passive_upper`` of every joint in
``additional_parameters.joints`` (the ranges the toolbox fitted its paths on). Coordinates without an entry keep the
OpenSim range.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

GENERATOR_VERSION = 2
MAX_SHORTENING_VELOCITY = 10.0      # optimal fibre lengths per second when the model has none, as in the toolbox
PARAMETERS = ("lceopt", "pennatopt", "kactive", "fmax", "vmax", "tact", "tdeact", "flen", "lslack")
OSIM_NAMES = {"lceopt": "optimal_fiber_length", "pennatopt": "pennation_angle_at_optimal", "kactive": "KshapeActive",
              "fmax": "max_isometric_force", "flen": "Flen", "lslack": "tendon_slack_length",
              "tact": "activation_time_constant", "tdeact": "deactivation_time_constant"}


def fit_ranges(joints_cfg):
    """
    Fit ranges of the coordinates a model yaml gives.

    Parameters
    ----------
    joints_cfg : dict or None
        ``additional_parameters.joints`` of the model yaml.

    Returns
    -------
    dict
        Coordinate name to ``(lower, upper)`` [rad] for every joint with ``passive_lower`` and ``passive_upper``.
    """
    return {name: (float(j["passive_lower"]), float(j["passive_upper"])) for name, j in (joints_cfg or {}).items()
            if isinstance(j, dict) and "passive_lower" in j and "passive_upper" in j}


def cache_key(osim, ranges=None, vmax=MAX_SHORTENING_VELOCITY):
    """
    What the data is made from, as a hash: the model file, the fit ranges, the default shortening velocity, the fit
    settings of `OsimParser` and the version of this generator.
    """
    from biosym.model.parsers.osim_parser import OsimParser

    hasher = hashlib.sha256(Path(osim).read_bytes())
    settings = {"ranges": {k: [float(v[0]), float(v[1])] for k, v in sorted((ranges or {}).items())}, "vmax": float(vmax),
                "version": GENERATOR_VERSION, "path_fit": sorted(OsimParser._TOOLBOX_FIT.items())}
    hasher.update(json.dumps(settings, sort_keys=True).encode())
    return hasher.hexdigest()


def cache_dir():
    """Folder of the managed muscle data files."""
    return Path(os.environ.get("BIOSYM_CACHE_DIR", os.path.expanduser("~/.biosym"))) / "muscle_data"


def is_current(path, key):
    """Whether ``path`` exists and was made from the inputs that hash to ``key``."""
    path = Path(path)
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return "cache_key" in data.files and str(data["cache_key"]) == key
    except (OSError, ValueError):
        return False


def shifted_terms(exponents, coeffs, q0, l0):
    """
    An offset polynomial ``l0 + sum_t c_t prod_j (q_j - q0_j)^e_tj`` as a polynomial of ``q`` itself.

    Parameters
    ----------
    exponents : array-like of int
        Exponent of every coordinate in every term, shape ``(terms, k)``.
    coeffs : array-like of float
        Coefficient of every term, shape ``(terms,)``.
    q0 : array-like of float
        Offsets (default pose) of the ``k`` coordinates.
    l0 : float
        Value of the polynomial at ``q0``.

    Returns
    -------
    tuple
        Exponents ``(terms, k)`` with the constant term first, and their coefficients ``(terms,)``.
    """
    k = len(q0)
    out = {(0,) * k: float(l0)}
    for e, c in zip(np.asarray(exponents).reshape(-1, k), coeffs):
        e = tuple(int(x) for x in e)
        # (q - q0)^e = prod_j sum_i C(e_j, i) q^i (-q0)^(e_j - i)
        parts = [{i: math.comb(e[j], i) * (-q0[j]) ** (e[j] - i) for i in range(e[j] + 1)} for j in range(k)]
        partial = {(): float(c)}
        for j in range(k):
            partial = {key + (i,): v * w for key, v in partial.items() for i, w in parts[j].items()}
        for key, v in partial.items():
            out[key] = out.get(key, 0.0) + v
    keys = sorted((key for key, v in out.items() if v != 0.0 or key == (0,) * k), key=lambda key: (sum(key), key))
    keys.remove((0,) * k)
    keys.insert(0, (0,) * k)
    return np.array(keys, dtype=int), np.array([out[key] for key in keys])


def generate(osim, out, ranges=None, vmax=MAX_SHORTENING_VELOCITY, verbose=True):
    """
    Fit the muscle paths of an OpenSim model, read the muscle parameters and write the muscle data file.

    Parameters
    ----------
    osim : str or Path
        The OpenSim model with ``Thelen2003Muscle`` muscles.
    out : str or Path
        File to write (``.npz``).
    ranges : dict, optional
        Coordinate name to ``(lower, upper)`` [rad] to fit over (see `fit_ranges`); others keep the OpenSim range.
    vmax : float, optional
        Maximum shortening velocity for muscles that do not define one.
    verbose : bool, optional
        Print what is fitted.

    Returns
    -------
    pathlib.Path
        ``out``.
    """
    from biosym.model.parsers.osim_parser import OsimParser

    ranges = ranges or {}
    parser = OsimParser(str(osim), fit_muscle_paths=False)
    coordinates = parser.model.updCoordinateSet()
    for name, (lo, hi) in ranges.items():
        if coordinates.getIndex(name) >= 0 and hi > lo:
            coordinates.get(name).setRangeMin(float(lo))
            coordinates.get(name).setRangeMax(float(hi))
    for name, fit in parser._fit_muscle_paths(path_fit="toolbox").items():
        for f in parser.data["forces"]:
            if f["name"] == name:
                f["parameters"]["_fitted_path"] = fit
    muscles = [f for f in parser.data["forces"] if "_fitted_path" in f.get("parameters", {})]
    if not muscles:
        raise ValueError(f"{osim}: no muscles to make muscle data of.")
    n = len(muscles)
    values = {k: np.zeros(n) for k in PARAMETERS}
    paths, fitted = [], {}
    for i, f in enumerate(muscles):
        p = f["parameters"]
        for key, source in OSIM_NAMES.items():
            values[key][i] = float(p[source])
        values["vmax"][i] = float(p.get("max_contraction_velocity", vmax))
        fit = p["_fitted_path"]
        q0 = np.asarray(fit["q0"], dtype=float)
        paths.append((list(fit["coords"]),) + shifted_terms(np.asarray(fit["exponents"]).reshape(-1, len(q0)),
                                                             fit["coeffs"], q0, fit["L0"]))
        for name, (lo, hi) in fit["ranges"].items():
            old = fitted.get(name, (lo, hi))
            fitted[name] = (min(old[0], lo), max(old[1], hi))
    kmax = max(len(c) for c, _, _ in paths)
    tmax = max(len(co) for _, _, co in paths)
    coefs, expon = np.zeros((n, tmax)), np.zeros((n, tmax, kmax), dtype=int)
    coords = np.full((n, kmax), "", dtype="U32")
    for i, (names, e, co) in enumerate(paths):
        coefs[i, :len(co)] = co
        expon[i, :len(co), :len(names)] = e
        coords[i, :len(names)] = names
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial_out = out.with_name(out.name + ".part.npz")
    np.savez_compressed(partial_out, names=np.array([f["name"] for f in muscles]), coords=coords, coefs=coefs,
                        expon=expon, **values, dof_names=np.array(list(fitted)),
                        range_muscle_moment=np.array([fitted[d] for d in fitted]),
                        cache_key=cache_key(osim, ranges, vmax))
    os.replace(partial_out, out)      # a fit that was interrupted never leaves a half-written file behind
    if verbose:
        print(f"gait3d_muscle_data: {n} muscles of {osim} -> {out} (up to {kmax} coordinates, {tmax} terms)")
    return out


def ensure(osim, out=None, ranges=None, vmax=MAX_SHORTENING_VELOCITY, verbose=True):
    """
    Path of up-to-date muscle data for a model: the managed cache file, made when it is missing or stale.

    Parameters
    ----------
    osim : str or Path
        The OpenSim model.
    out : str or Path, optional
        File to keep the data in; default the managed cache (`cache_dir`), named by the hash of its inputs.
    ranges : dict, optional
        Fit ranges, see `fit_ranges`.
    vmax : float, optional
        Maximum shortening velocity for muscles that do not define one.
    verbose : bool, optional
        Print when a fit is needed.

    Returns
    -------
    pathlib.Path
        The file.
    """
    key = cache_key(osim, ranges, vmax)
    out = Path(out) if out is not None else cache_dir() / f"{key[:24]}.npz"
    if not is_current(out, key):
        if verbose:
            print(f"gait3d_muscle_data: fitting the muscle paths of {osim} (about 20 s for 92 muscles)")
        generate(osim, out, ranges, vmax, verbose)
    return out
