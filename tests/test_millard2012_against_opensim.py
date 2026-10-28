"""Millard2012's constitutive curves must match OpenSim's own.

OpenSim builds a `Millard2012EquilibriumMuscle`'s four curves as piecewise
**quintic Bezier** splines (`SmoothSegmentedFunction`). Those cannot be evaluated
in JAX directly: the Bezier is parametric -- `x(u)` and `y(u)` -- so getting `y`
at a given `x` needs a Newton inversion of `x(u)`, and an iterative root-find
inside a collocation constraint is something to avoid rather than differentiate
through. `OsimParser._sample_millard_curves` therefore samples the curve OpenSim
actually has and stores a piecewise **quintic Hermite** spline in `x`, matching
value, first and second derivative at every knot (so C2, the same smoothness
class as the Bezier it replaces).

That substitution is what this file checks, and it needs checking for the same
reason the muscle path fit did: nothing else compares the approximation against
the thing approximated. Before this, biosym's `Millard2012` used a fixed-width
Gaussian, a hand-rolled Hill hyperbola and a quadratic tendon with *hardcoded*
shape constants -- registered for the `Millard2012EquilibriumMuscle` XML tag while
silently ignoring whatever the model file specified, and with no test at all.

Three regimes, and the second and third are the ones that earn their place:

  * **inside the domain**, sampled off the knots -- a spline agrees at its own
    knots by construction, so testing there proves nothing;
  * **outside the domain**, where OpenSim extrapolates linearly. This is not a
    safety fallback but load-bearing physics: the tendon curve's domain ends at
    a normalised force of 0.667, and the linear region carries it to exactly 1.0
    at the muscle's `strain_at_one_norm_force`;
  * **finiteness of value and both AD modes at absurd inputs**. This is the
    property Thelen's exponential tendon lacked, and it is the whole reason the
    linear extrapolation must be reproduced rather than clamped away.
"""

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

opensim = pytest.importorskip("opensim")

from biosym.model.parsers.osim_parser import OsimParser  # noqa: E402
from biosym.model.actuators.actuator_models.millard2012 import Millard2012  # noqa: E402

# Measured worst case at 257 knots (scratch/check_millard_curve_fit.py), with
# headroom. Values are normalised force multipliers of order 1, so 1e-6 is
# already far below anything physically meaningful. Slope tolerance is looser
# because a spline tracks a curve's value better than its derivative -- and the
# derivative is what the constraint Jacobian sees, so it is checked, not skipped.
_VALUE_TOL = 1e-6
_SLOPE_TOL = 1e-3


@pytest.fixture(scope="module")
def curves():
    """{curve_name: (OpenSim curve object, sampled fit)} for a default muscle.

    The muscle is kept alive on the returned mapping, and that is not
    decoration: `getTendonForceLengthCurve()` and friends hand back SWIG
    references *into* the muscle, so letting the muscle be garbage-collected
    leaves them dangling and the next `calcValue` segfaults the interpreter --
    no traceback, no test failure, just a dead process. An earlier version of
    this fixture did exactly that.
    """
    muscle = opensim.Millard2012EquilibriumMuscle()
    parser = OsimParser.__new__(OsimParser)   # only _sample_one_curve is used
    out = {"_owner": muscle}
    for key, accessor, _arg in OsimParser._MILLARD_CURVES:
        curve = getattr(muscle, accessor)()
        out[key] = (curve, parser._sample_one_curve(curve))
    return out


def _muscle_with(fit_by_curve, n=1):
    """A minimal Millard2012 carrying the given curves, for JAX-side evaluation."""
    dicts = [{
        "name": f"m{i}",
        "parameters": {
            "max_isometric_force": 1000.0, "optimal_fiber_length": 0.1,
            "tendon_slack_length": 0.2, "pennation_angle_at_optimal": 0.0,
            "_fitted_curves": fit_by_curve,
            "_fitted_path": {"L0": 0.3, "coords": ["j0"], "q0": [0.0],
                             "exponents": [[1]], "coeffs": [0.01], "ranges": {}},
        },
    } for i in range(n)]
    return Millard2012(dicts, ["j0"])


@pytest.mark.parametrize("key", [k for k, _, _ in OsimParser._MILLARD_CURVES])
def test_spline_matches_opensim_inside_domain(curves, key):
    """Sampled off the knots -- on-knot agreement is by construction."""
    curve, fit = curves[key]
    act = _muscle_with({key: fit})
    # 997 is coprime with the interval count, so points land between knots.
    xs = np.linspace(fit["lo"], fit["hi"], 997)

    mine = np.asarray(act._eval_curve(key, jnp.asarray(xs)[None, :]))[0]
    true = np.array([curve.calcValue(float(x)) for x in xs])
    worst = np.abs(mine - true).max()
    assert worst < _VALUE_TOL, (
        f"{key}: worst value error {worst:.2e} at x="
        f"{xs[np.argmax(np.abs(mine - true))]:.5f}")


@pytest.mark.parametrize("key", [k for k, _, _ in OsimParser._MILLARD_CURVES])
def test_spline_slope_matches_opensim(curves, key):
    """The derivative is what the constraint Jacobian sees."""
    curve, fit = curves[key]
    act = _muscle_with({key: fit})

    def value(x):
        return act._eval_curve(key, x[None, :])[0].sum()

    xs = np.linspace(fit["lo"], fit["hi"], 401)
    mine = np.asarray(jax.grad(value)(jnp.asarray(xs)))
    true = np.array([curve.calcDerivative(float(x), 1) for x in xs])
    worst = np.abs(mine - true).max()
    assert worst < _SLOPE_TOL, f"{key}: worst slope error {worst:.2e}"


@pytest.mark.parametrize("key", [k for k, _, _ in OsimParser._MILLARD_CURVES])
def test_linear_extrapolation_matches_opensim(curves, key):
    """Outside the domain OpenSim is linear, and that region is real physics.

    The tendon curve reaches a normalised force of only 0.667 at the end of its
    Bezier domain; the linear region is where it gets to 1.0. Clamping instead of
    extrapolating would silently cap every tendon in the model at two thirds of
    its force.
    """
    curve, fit = curves[key]
    act = _muscle_with({key: fit})
    width = fit["hi"] - fit["lo"]
    xs = np.concatenate([
        np.linspace(fit["lo"] - 5 * width, fit["lo"], 200),
        np.linspace(fit["hi"], fit["hi"] + 5 * width, 200),
    ])

    mine = np.asarray(act._eval_curve(key, jnp.asarray(xs)[None, :]))[0]
    true = np.array([curve.calcValue(float(x)) for x in xs])
    worst = np.abs(mine - true).max()
    assert worst < _VALUE_TOL, f"{key}: worst extrapolation error {worst:.2e}"


def test_tendon_reaches_one_at_strain_at_one_norm_force(curves):
    """The named property of the tendon curve, which lives in the linear region."""
    curve, fit = curves["tendon_force_length"]
    act = _muscle_with({"tendon_force_length": fit})
    muscle = opensim.Millard2012EquilibriumMuscle()
    x = 1.0 + muscle.getTendonForceLengthCurve().get_strain_at_one_norm_force()

    mine = float(np.asarray(act._eval_curve("tendon_force_length",
                                            jnp.array([[x]])))[0, 0])
    assert abs(mine - 1.0) < 1e-6, (
        f"tendon force at strain_at_one_norm_force is {mine:.6f}, not 1.0")
    assert abs(mine - curve.calcValue(x)) < _VALUE_TOL


@pytest.mark.parametrize("key", [k for k, _, _ in OsimParser._MILLARD_CURVES])
def test_finite_value_and_gradients_at_absurd_inputs(curves, key):
    """Bounded for any input, in value and in both AD modes.

    This is the property Thelen's tendon lacked: its exponential toe branch was
    evaluated for every strain, overflowed to `inf`, and reverse-mode AD turned
    that into NaN gradients which the sparsity detector then counted as
    structural nonzeros. Millard's curves are linear outside their domain, so no
    input can produce a non-finite result -- but only if the implementation
    actually extrapolates rather than evaluating the polynomial out there, which
    is what this pins.
    """
    _curve, fit = curves[key]
    act = _muscle_with({key: fit})
    width = fit["hi"] - fit["lo"]
    xs = jnp.asarray(np.concatenate([
        [-1e6, -1e3, -50.0], np.linspace(fit["lo"] - 100 * width,
                                         fit["hi"] + 100 * width, 300),
        [50.0, 1e3, 1e6],
    ]))

    values = np.asarray(act._eval_curve(key, xs[None, :]))
    assert np.isfinite(values).all(), f"{key}: non-finite value"

    def total(x):
        return act._eval_curve(key, x[None, :])[0].sum()

    grads = np.asarray(jax.grad(total)(xs))
    assert np.isfinite(grads).all(), f"{key}: non-finite reverse-mode gradient"

    tangents = np.asarray(jax.jvp(total, (xs,), (jnp.ones_like(xs),))[1])
    assert np.isfinite(tangents).all(), f"{key}: non-finite forward-mode tangent"


def test_all_four_curves_are_distinct(curves):
    """Guard against wiring the same curve into several slots.

    Each curve takes a *different* normalised argument -- fibre length, fibre
    velocity, tendon length -- and swapping two would still evaluate, still be
    finite, and still be wrong. Their domains differ, so this catches it.
    """
    domains = {k: (round(f["lo"], 6), round(f["hi"], 6))
               for k, v in curves.items() if k != "_owner"
               for _c, f in [v]}
    assert len(set(domains.values())) == len(domains), (
        f"two curves share a domain, which suggests a duplicated accessor: {domains}")
