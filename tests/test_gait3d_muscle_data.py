"""Muscle data of `Gait3dMuscle` from an OpenSim model: the polynomial rewrite, the cache key and the managed cache."""

import numpy as np
import pytest

pytest.importorskip("opensim")

from biosym.model.actuators import gait3d_muscle_data as gmd  # noqa: E402


def _offset_polynomial(exponents, coeffs, q0, l0, q):
    value = np.full(q.shape[0], l0, dtype=float)
    for e, c in zip(exponents, coeffs):
        value += c * np.prod((q - q0) ** np.asarray(e), axis=1)
    return value


def test_shifted_terms_is_the_same_polynomial():
    rng = np.random.default_rng(0)
    k = 3
    exponents = np.array([e for e in np.ndindex(4, 4, 4) if 0 < sum(e) <= 4])
    coeffs = rng.normal(size=len(exponents))
    q0 = rng.uniform(-0.5, 0.5, size=k)
    l0 = 0.37
    new_exponents, new_coeffs = gmd.shifted_terms(exponents, coeffs, q0, l0)
    assert not new_exponents[0].any(), "the constant term comes first"
    q = rng.uniform(-1.0, 1.0, size=(50, k))
    absolute = sum(c * np.prod(q ** e, axis=1) for e, c in zip(new_exponents, new_coeffs))
    assert np.allclose(absolute, _offset_polynomial(exponents, coeffs, q0, l0, q), atol=1e-12)


def test_fit_ranges_reads_the_passive_ranges_of_the_yaml():
    joints = {"knee_angle_r": {"passive_lower": -1.0, "passive_upper": 0.1, "damping": 1.0},
              "mtp_angle_r": {"damping": 2.0}, "hip_flexion_r": {"passive_lower": -0.5}}
    assert gmd.fit_ranges(joints) == {"knee_angle_r": (-1.0, 0.1)}
    assert gmd.fit_ranges(None) == {}


def test_cache_key_follows_its_inputs(tmp_path):
    osim = tmp_path / "model.osim"
    osim.write_bytes(b"<OpenSimDocument>a</OpenSimDocument>")
    ranges = {"knee_angle_r": (-1.0, 0.1)}
    key = gmd.cache_key(osim, ranges)
    assert key == gmd.cache_key(osim, dict(ranges))
    assert key != gmd.cache_key(osim, {"knee_angle_r": (-1.0, 0.2)})
    assert key != gmd.cache_key(osim, ranges, vmax=12.0)
    osim.write_bytes(b"<OpenSimDocument>b</OpenSimDocument>")
    assert key != gmd.cache_key(osim, ranges)


def test_ensure_fits_once_and_again_only_when_the_inputs_change(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOSYM_CACHE_DIR", str(tmp_path / "cache"))
    osim = tmp_path / "model.osim"
    osim.write_bytes(b"<OpenSimDocument/>")
    calls = []

    def fake_generate(osim_file, out, ranges=None, vmax=gmd.MAX_SHORTENING_VELOCITY, verbose=True):
        calls.append(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, cache_key=gmd.cache_key(osim_file, ranges, vmax))
        return out

    monkeypatch.setattr(gmd, "generate", fake_generate)
    ranges = {"knee_angle_r": (-1.0, 0.1)}
    first = gmd.ensure(osim, None, ranges, verbose=False)
    assert first.parent == tmp_path / "cache" / "muscle_data" and len(calls) == 1
    assert gmd.ensure(osim, None, ranges, verbose=False) == first and len(calls) == 1          # reused
    assert gmd.ensure(osim, None, {"knee_angle_r": (-1.0, 0.3)}, verbose=False) != first and len(calls) == 2
    named = tmp_path / "mine.npz"
    assert gmd.ensure(osim, named, ranges, verbose=False) == named and len(calls) == 3         # made where asked
    named.write_bytes(b"not an npz")                                                           # damaged: refitted
    gmd.ensure(osim, named, ranges, verbose=False)
    assert len(calls) == 4


def test_stepwise_select_finds_the_few_terms_that_make_the_data_and_stops():
    from biosym.model.parsers.osim_parser import _stepwise_select
    rng = np.random.default_rng(0)
    A = rng.normal(size=(200, 12))
    b = 2.0 * A[:, 3] - 1.5 * A[:, 7] + 0.5 * A[:, 1]
    chosen, coeffs = _stepwise_select(A, b)
    assert sorted(chosen) == [1, 3, 7]                                  # relerror 5 % reached after the third term
    assert np.allclose(coeffs[np.argsort(chosen)], [0.5, 2.0, -1.5])
    assert len(_stepwise_select(A, b, max_terms=2)[0]) == 2             # the cap on the number of terms
    assert len(_stepwise_select(A, A[:, 0] * 0 + 1.0, min_error_change=0.5)[0]) <= 2   # stops when a term gains too little


def test_shifted_terms_drops_terms_that_cancel_exactly():
    exponents, coeffs = gmd.shifted_terms([[2, 1]], [3.0], np.zeros(2), 1.0)
    assert exponents.tolist() == [[0, 0], [2, 1]] and np.allclose(coeffs, [1.0, 3.0])
