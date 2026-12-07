"""Thelen2003 muscle curves must match OpenSim's own Thelen2003Muscle.

The curves ARE this model. Everything structural -- the [Lce, a, e] state
layout, activation dynamics, the fitted muscle-tendon path polynomials and their
analytic moment arms, the direct-collocation constraint/Jacobian machinery -- is
inherited unchanged from `Millard2012`. So the curves are what has to be checked,
and against OpenSim rather than against the Millard template they were written
from, which would only prove they were copied consistently.

`thelen2003.muscle_equations` calls exactly the functions tested here, so a
passing test cannot drift from what the solver actually evaluates.

OpenSim's normalised-curve accessors (`calcActiveForceLengthMultiplier` and
friends) are not exposed in these Python bindings, so the reference values are
read off a realised state instead: set the fibre length, realise, and read
`getActiveForceLengthMultiplier(state)`.
"""

import numpy as np
import pytest

import jax
# These curves are exact closed forms, so the only error should be rounding --
# but JAX defaults to float32, which alone costs ~5e-8 and would force a
# tolerance loose enough to hide a real discrepancy. x64 keeps the test honest.
jax.config.update("jax_enable_x64", True)

opensim = pytest.importorskip("opensim")

from biosym.model.actuators.actuator_models import thelen2003

MODEL = "tests/models/gait3d_pelvis213.osim"

# The curves are closed-form algebra, so anything above rounding is a real
# discrepancy. Measured: exactly 0.0 for both force-length curves.
TOL = 1e-12

# The tendon is compared against OpenSim's own tendon force and agrees to
# 6.4e-4 of Fmax -- see test_tendon_force_matches_opensim for why it is not
# 1e-12 like the force-length curves.
TENDON_TOL = 1e-3


@pytest.fixture(scope="module")
def osim_muscle():
    model = opensim.Model(MODEL)
    state = model.initSystem()
    muscle = opensim.Thelen2003Muscle.safeDownCast(model.getMuscles().get(0))
    muscle.setActivation(state, 1.0)
    model.equilibrateMuscles(state)
    params = {
        "eps_t0": muscle.get_FmaxTendonStrain(),
        "eps_m0": muscle.get_FmaxMuscleStrain(),
        "gamma": muscle.get_KshapeActive(),
        "kpe": muscle.get_KshapePassive(),
        "Af": muscle.get_Af(),
        "Flen": muscle.get_Flen(),
    }
    return model, state, muscle, params


def test_model_overrides_the_opensim_defaults(osim_muscle):
    """This model is only a meaningful test if it does NOT ship the defaults.

    gait3d_pelvis213 overrides three of the four curve parameters, so a
    Thelen implementation that hard-coded OpenSim's defaults would disagree
    here -- which is the point of reading them per muscle.
    """
    _model, _state, _muscle, p = osim_muscle
    assert p["gamma"] != thelen2003._DEFAULT_KSHAPE_ACTIVE
    assert p["Af"] != thelen2003._DEFAULT_AF
    assert p["Flen"] != thelen2003._DEFAULT_FLEN
    assert p["eps_t0"] != thelen2003._DEFAULT_FMAX_TENDON_STRAIN


def test_active_force_length_matches_opensim(osim_muscle):
    model, state, muscle, p = osim_muscle
    lceopt = muscle.getOptimalFiberLength()
    worst = 0.0
    for Lce in np.linspace(0.5, 1.5, 21):
        muscle.setFiberLength(state, float(Lce * lceopt))
        model.realizeDynamics(state)
        theirs = muscle.getActiveForceLengthMultiplier(state)
        mine = float(thelen2003.active_force_length(Lce, p["gamma"]))
        worst = max(worst, abs(mine - theirs))
    assert worst < TOL, f"active force-length differs from OpenSim by {worst:.3e}"


def test_passive_force_length_matches_opensim(osim_muscle):
    model, state, muscle, p = osim_muscle
    lceopt = muscle.getOptimalFiberLength()
    worst = 0.0
    for Lce in np.linspace(0.5, 1.5, 21):
        muscle.setFiberLength(state, float(Lce * lceopt))
        model.realizeDynamics(state)
        theirs = muscle.getPassiveForceMultiplier(state)
        mine = float(thelen2003.passive_force_length(Lce, p["kpe"], p["eps_m0"]))
        worst = max(worst, abs(mine - theirs))
    assert worst < TOL, f"passive force-length differs from OpenSim by {worst:.3e}"


def test_force_velocity_endpoints(osim_muscle):
    """Thelen eq. 6's defining values, which pin both branches and their join.

    NOT validated against OpenSim, and not for want of trying. There is no
    setter for fibre velocity; `Thelen2003Muscle::ignore_tendon_compliance` --
    which would make the fibre track the path rigidly -- raises "not currently
    implemented"; and driving the crossed coordinates' speeds leaves
    `getNormalizedFiberVelocity` at exactly 0, because with an elastic tendon
    the fibre velocity is a state that only a time integration develops.

    So these are the analytic conditions the curve must satisfy: they catch a
    mis-derived branch, a sign error, or a wrong limit, but NOT a wrong interior
    shape. That is a real gap, and the honest statement of this model's
    validation status.
    """
    _model, _state, _muscle, p = osim_muscle
    Af, Flen = p["Af"], p["Flen"]

    # Isometric: both branches meet at 1.
    assert abs(float(thelen2003.force_velocity(0.0, Af, Flen)) - 1.0) < TOL
    # Maximum shortening velocity: force vanishes.
    assert abs(float(thelen2003.force_velocity(-1.0, Af, Flen))) < TOL
    # Fast lengthening tends to Flen from below, never exceeding it.
    fast = float(thelen2003.force_velocity(50.0, Af, Flen))
    assert fast < Flen and fast > 0.95 * Flen
    # Monotone increasing across the join.
    v = np.linspace(-0.9, 5.0, 200)
    f = np.asarray(thelen2003.force_velocity(v, Af, Flen))
    assert np.all(np.diff(f) > 0), "force-velocity is not monotone increasing"


def test_tendon_force_matches_opensim(osim_muscle):
    """The tendon curve against OpenSim's own tendon force, not just its shape.

    Sweeping fibre length varies tendon strain (muscle-tendon length is fixed by
    the pose), so `getTendonStrain` / `getTendonForce` give a real reference
    curve. Only strains >= 0 are compared: in compression OpenSim clamps to zero
    and so does this model, but the *strain* there is meaningless to match.

    6.4e-4 of Fmax is the measured agreement -- looser than the force-length
    curves' 1e-12 because the tendon's published constants (F_toe = 0.33,
    k_toe = 3, k_lin = 1.712) are rounded in Thelen (2003), and OpenSim carries
    slightly different internal values. This bound is measured; tightening it
    would mean matching OpenSim's constants exactly rather than the paper's.
    """
    model, state, muscle, p = osim_muscle
    fmax = muscle.getMaxIsometricForce()
    lceopt = muscle.getOptimalFiberLength()
    muscle.setActivation(state, 0.0)
    model.equilibrateMuscles(state)

    worst, compared = 0.0, 0
    for Lce in np.linspace(0.55, 1.0, 30):
        muscle.setFiberLength(state, float(Lce * lceopt))
        model.realizeDynamics(state)
        strain = muscle.getTendonStrain(state)
        if strain < 0.0:
            continue
        theirs = muscle.getTendonForce(state) / fmax
        mine = float(thelen2003.tendon_force(strain, p["eps_t0"]))
        worst = max(worst, abs(mine - theirs))
        compared += 1
    assert compared >= 5, f"only {compared} points had non-negative tendon strain"
    assert worst < TENDON_TOL, (
        f"tendon force differs from OpenSim by {worst:.3e} of Fmax "
        f"over {compared} points")


def test_tendon_curve_shape(osim_muscle):
    """Thelen's published constants give 0.9994 at eps_t0, not exactly 1.

    Asserting the real value rather than 1.0 keeps this honest: a future change
    that "fixed" it to exactly 1 would no longer be Thelen (2003).
    """
    _model, _state, _muscle, p = osim_muscle
    eps_t0 = p["eps_t0"]
    at_ref = float(thelen2003.tendon_force(eps_t0, eps_t0))
    assert 0.999 < at_ref < 1.0, f"tendon force at eps_t0 is {at_ref:.6f}"

    # A tendon cannot push.
    assert float(thelen2003.tendon_force(-0.01, eps_t0)) == 0.0
    assert float(thelen2003.tendon_force(0.0, eps_t0)) == 0.0

    # Continuous across the toe/linear join.
    eps_toe = thelen2003._TOE_STRAIN_FRACTION * eps_t0
    below = float(thelen2003.tendon_force(eps_toe - 1e-9, eps_t0))
    above = float(thelen2003.tendon_force(eps_toe + 1e-9, eps_t0))
    assert abs(below - above) < 1e-6, "toe and linear regions do not meet"
    assert abs(below - thelen2003._F_TOE) < 1e-6

    # Monotone increasing in strain.
    strains = np.linspace(0.0, 3 * eps_t0, 200)
    forces = np.asarray(thelen2003.tendon_force(strains, eps_t0))
    assert np.all(np.diff(forces) >= 0)


def test_tendon_force_is_finite_and_differentiable_at_extreme_strain():
    """The toe branch must not overflow, in value *or* in either AD mode.

    `tendon_force`'s toe region is `exp(3 * eps_t / eps_toe)` with
    `eps_toe ~ 0.024`, so the exponent passes float64's `exp` limit (709) at a
    tendon strain of roughly 5-6. `jnp.where` discards that branch's value once
    the strain leaves the toe region, but **differentiation does not discard its
    derivative**: reverse mode multiplies the branch's `inf` derivative by a zero
    cotangent and yields NaN, and forward mode can do the same.

    This is not hypothetical and was not cheap. Those NaNs propagated into
    IPOPT's declared sparsity pattern -- `problem.jacobianstructure` detects
    structure by sampling and counts NaN as a nonzero, so **65,719 of the
    muscle-driven problem's 147,165 declared Jacobian entries were NaN sites**,
    45% of the pattern. It went unnoticed because the constraint *value* is
    finite throughout; only the derivative is poisoned.

    Strains here run to 50, far past anything physiological, on purpose: the
    optimiser reaches states the modeller would not, and the whole point of the
    clamp is that the discarded branch stays finite no matter what it is fed.

    This replaces a test that checked the same property indirectly, via NaN
    counts in the assembled muscle Jacobian. That one needed a 4-minute model
    build and a witness state that had to be re-found whenever the muscle path
    fit changed. This checks the defect itself, in milliseconds.
    """
    import jax.numpy as jnp

    for eps_t0 in (0.02, 0.033, 0.04, 0.049, 0.10):
        eps_toe = thelen2003._TOE_STRAIN_FRACTION * eps_t0
        # Spans compression, the toe region, the join, and far beyond it.
        strains = np.concatenate([
            np.linspace(-0.5, 0.0, 20),
            np.linspace(0.0, eps_toe, 20),
            np.linspace(eps_toe, 50.0, 200),
        ])

        values = np.asarray(thelen2003.tendon_force(jnp.asarray(strains), eps_t0))
        assert np.isfinite(values).all(), (
            f"non-finite tendon force at eps_t0={eps_t0}: "
            f"strain {strains[~np.isfinite(values)][:3]}")

        def scalar(e, ref=eps_t0):
            return thelen2003.tendon_force(e, ref)

        grads = np.array([float(jax.grad(scalar)(float(e))) for e in strains])
        assert np.isfinite(grads).all(), (
            f"non-finite reverse-mode gradient at eps_t0={eps_t0}: "
            f"strain {strains[~np.isfinite(grads)][:3]}")

        tangents = np.array([
            float(jax.jvp(scalar, (float(e),), (1.0,))[1]) for e in strains])
        assert np.isfinite(tangents).all(), (
            f"non-finite forward-mode tangent at eps_t0={eps_t0}: "
            f"strain {strains[~np.isfinite(tangents)][:3]}")

        # Forward and reverse must agree -- a clamp that silently changed the
        # derivative on the *selected* branch would still be finite, and wrong.
        assert np.allclose(grads, tangents, rtol=1e-10, atol=1e-12)


def test_thelen_muscles_are_registered_and_buildable():
    """The parser must build Thelen2003Muscle rather than skipping it.

    Before this model existed every one of gait3d_pelvis213's 92 muscles was
    dropped with "not an actuator type we build", leaving the model unactuated.
    """
    from biosym.model.actuators import actuator_parser

    assert "Thelen2003Muscle" in actuator_parser._OSIM_READERS
    assert "Thelen2003Muscle" in actuator_parser._ACTUATOR_BUILDERS
    assert issubclass(thelen2003.Thelen2003,
                      __import__("biosym.model.actuators.actuator_models.millard2012",
                                 fromlist=["Millard2012"]).Millard2012)
