
import warnings

import jax.numpy as jnp

from .millard2012 import Millard2012

# OpenSim Thelen2003Muscle property defaults, used when a model omits them.
# (OpenSim/Simulation/Model/Thelen2003Muscle.h)
_DEFAULT_FMAX_TENDON_STRAIN = 0.04   # tendon strain at max isometric force
_DEFAULT_FMAX_MUSCLE_STRAIN = 0.6    # passive fibre strain at max isometric force
_DEFAULT_KSHAPE_ACTIVE = 0.45        # Gaussian width of the active force-length curve
_DEFAULT_KSHAPE_PASSIVE = 4.0        # exponential shape of the passive curve
_DEFAULT_AF = 0.25                   # Hill force-velocity shape factor
_DEFAULT_FLEN = 1.4                  # max eccentric force multiplier
_DEFAULT_VMAX = 10.0                 # optimal fibre lengths per second

# Tendon curve constants, fixed in Thelen (2003) eq. 8 and not exposed as
# OpenSim properties: the exponential toe region joins the linear region at
# strain `_TOE_STRAIN_FRACTION * FmaxTendonStrain`, where the normalised force
# is `_F_TOE`.
_F_TOE = 0.33
_K_TOE = 3.0
_TOE_STRAIN_FRACTION = 0.609
_K_LIN = 1.712


# --------------------------------------------------------------------------
# The four constitutive curves, as standalone functions.
#
# These are the entire content of this model -- everything structural is
# inherited from Millard2012 -- so they are pulled out of `muscle_equations` to
# be testable in isolation against OpenSim, without building a whole biosym
# model. `muscle_equations` calls exactly these, so the test cannot drift from
# what the solver runs.
#
# All are written with `jnp.where` rather than Python branches so they stay
# differentiable under JAX, and all take/return normalised quantities.
# --------------------------------------------------------------------------

def active_force_length(Lce_norm, gamma):
    """Thelen eq. 4: Gaussian of width sqrt(gamma), peaking at 1 at Lce = Lopt."""
    x = Lce_norm - 1.0
    return jnp.exp(-(x * x) / gamma)


def passive_force_length(Lce_norm, kpe, eps_m0):
    """Thelen eq. 3: exponential above optimal length, zero below."""
    x = Lce_norm - 1.0
    return jnp.where(
        x > 0,
        (jnp.exp(kpe * x / eps_m0) - 1.0) / (jnp.exp(kpe) - 1.0),
        0.0,
    )


def force_velocity(v_norm, Af, Flen):
    """Thelen eq. 6, in fibre lengths per second normalised by vmax.

    Shortening is the classic Hill hyperbola; lengthening is
    `(Flen*v + c) / (v + c)` with `c = (Flen - 1) / (2 + 2/Af)`, written
    multiplied through by the shape factor. Both branches give 1 at v = 0, so
    they meet continuously, and lengthening tends to Flen.
    """
    concentric = (1.0 + v_norm) / jnp.maximum(1.0 - v_norm / Af, 1e-6)
    shape = 2.0 + 2.0 / Af
    eccentric = (Flen * v_norm * shape + (Flen - 1.0)) / jnp.maximum(
        v_norm * shape + (Flen - 1.0), 1e-6
    )
    return jnp.where(v_norm < 0, concentric, eccentric)


def tendon_force(eps_t, eps_t0):
    """Thelen eq. 8: exponential toe region joining a linear region.

    Zero in compression -- a tendon cannot push. The published constants make
    this reach 0.9994 (not exactly 1) at `eps_t = eps_t0`; that is a property of
    Thelen's numbers, not an error here.

    The toe branch's input is **clamped to the region where that branch is
    actually used**, which is not cosmetic. The exponent is
    `_K_TOE * eps_t / eps_toe` with `eps_toe ~ 0.024`, so it passes float64's
    `exp` limit (709) at a tendon strain of roughly 5-6 -- sooner for muscles
    with a smaller `FmaxTendonStrain`. Unclamped, `jnp.where` discards that
    branch's `inf` *value*, but differentiation does not discard its derivative:
    reverse mode multiplies `inf` by a zero cotangent and produces NaN, and
    forward mode can do the same. Those NaNs reached IPOPT -- 45% of the
    muscle-driven problem's declared Jacobian sparsity was NaN sites, because
    the sampling detector in `problem.jacobianstructure` counts NaN as a
    structural nonzero (see `muscle_model_review.md`, C4).

    Clamping with the *same predicate* as the outer `jnp.where` (rather than
    `jnp.minimum`, which could drift from it) bounds the exponent at `_K_TOE`,
    so `exp` never exceeds ~20. Where the toe branch is selected,
    `eps_for_toe == eps_t` exactly, so the returned value and its derivative are
    pointwise unchanged; only the discarded branch goes from `inf` to finite.
    """
    eps_toe = _TOE_STRAIN_FRACTION * eps_t0
    in_toe = eps_t <= eps_toe
    eps_for_toe = jnp.where(in_toe, eps_t, eps_toe)
    toe = (_F_TOE / (jnp.exp(_K_TOE) - 1.0)) * (
        jnp.exp(_K_TOE * eps_for_toe / jnp.maximum(eps_toe, 1e-9)) - 1.0
    )
    linear = (_K_LIN / jnp.maximum(eps_t0, 1e-9)) * (eps_t - eps_toe) + _F_TOE
    return jnp.where(eps_t <= 0.0, 0.0, jnp.where(in_toe, toe, linear))


class Thelen2003(Millard2012):
    """
    Thelen (2003) muscle model, as OpenSim's `Thelen2003Muscle`.

    Subclasses `Millard2012` because everything structural is shared: the
    [Lce, a, e] state layout, activation dynamics, the fitted path polynomials
    and their analytic moment arms, the direct-collocation constraint/Jacobian
    machinery inherited from `Hill2d`, and the pennation model. Only the four
    constitutive curves differ, so only `muscle_equations` is overridden.

    What actually changes relative to `Millard2012`:

    * **Tendon.** Thelen's tendon is an exponential toe region joining a linear
      region (eq. 8), not the quadratic Hill2d-family curve `Millard2012` reuses.
      This is the substantive difference: it sets tendon stiffness, and therefore
      how fibre and tendon share a given muscle-tendon length.
    * **Active force-length.** Same Gaussian shape, but parameterised by the
      model's own `KshapeActive` (gamma) rather than a fixed width --
      `exp(-(Lce-1)^2 / gamma)`. gait3d_pelvis213 ships 0.5, not the 0.45 default.
    * **Force-velocity.** Thelen's hyperbola in terms of `Af` and `Flen`, both
      read per muscle (gait3d uses Af = 0.3, Flen = 1.8, against defaults of
      0.25 and 1.4).
    * **Passive force-length.** Same exponential family, but with the model's
      `KshapePassive` rather than a hard-coded 4.0.

    Every one of those parameters is present in a Thelen2003Muscle block, so
    they are read per muscle and only fall back to the OpenSim defaults above
    when a model omits them.
    """

    def __init__(self, muscle_dicts, joint_names) -> None:
        warnings.warn(
            f"{len(muscle_dicts)} Thelen2003 muscle(s) are not suited for simulation: the force-velocity curve has a 2:1 "
            "slope jump at zero velocity and the passive and tendon curves are zero-clamped, which slows gradient-based "
            "solvers down. Override the muscle model in the model yaml with "
            "`additional_parameters: {actuators: {muscle_model: gait3d}}` (the muscle of the BioMAC-Sim-Toolbox) or "
            "`{muscle_model: degroote2016}` (smooth curves).",
            stacklevel=2,
        )
        super().__init__(muscle_dicts, joint_names)

        def _p(m, key, default):
            return float(m["parameters"].get(key, default))

        def _column(key, default):
            return jnp.array(
                [_p(m, key, default) for m in muscle_dicts], dtype=float
            )[:, jnp.newaxis]

        # Thelen's own parameters replace the Millard-family curve constants.
        # `k_see`/`tendon_strain`/`fiber_strain` inherited from Millard2012 are
        # left in place but unused by this class's muscle_equations.
        self.muscle_constants.update({
            "eps_t0": _column("FmaxTendonStrain", _DEFAULT_FMAX_TENDON_STRAIN),
            "eps_m0": _column("FmaxMuscleStrain", _DEFAULT_FMAX_MUSCLE_STRAIN),
            "gamma": _column("KshapeActive", _DEFAULT_KSHAPE_ACTIVE),
            "kpe": _column("KshapePassive", _DEFAULT_KSHAPE_PASSIVE),
            "Af": _column("Af", _DEFAULT_AF),
            "Flen": _column("Flen", _DEFAULT_FLEN),
            "vmax": _column("max_contraction_velocity", _DEFAULT_VMAX),
        })

    def muscle_equations(self, states, L_ce_dot, constants, model, return_moment_arm=False):
        """(F_ce, F_see, F_pee) in newtons, with Thelen's curves.

        `L_ce_dot` follows the same convention as `Millard2012.muscle_equations`:
        supplied by the caller rather than read from `states`, because fibre
        velocity is a derived backward-Euler quantity, not a decision variable.
        """
        Fmax = self.muscle_constants["fmax"]
        Lceopt = self.muscle_constants["lceopt"]
        Lslack = self.muscle_constants["lslack"]
        alpha0 = self.muscle_constants["alpha0"]
        vmax = self.muscle_constants["vmax"]
        eps_t0 = self.muscle_constants["eps_t0"]
        eps_m0 = self.muscle_constants["eps_m0"]
        gamma = self.muscle_constants["gamma"]
        kpe = self.muscle_constants["kpe"]
        Af = self.muscle_constants["Af"]
        Flen = self.muscle_constants["Flen"]

        if states.q.ndim < 2:
            Lce = states.actuator_model[self.idx["Lce"]][:, jnp.newaxis]
            Lce_dot = L_ce_dot[:, jnp.newaxis]
            a = states.actuator_model[self.idx["a"]][:, jnp.newaxis]
            q = states.q[:, jnp.newaxis]
        else:
            Lce = states.actuator_model[:, self.idx["Lce"]].T
            a = states.actuator_model[:, self.idx["a"]].T
            q = states.q.T
            Lce_dot = L_ce_dot.T

        Lm, moment_arm = self._length_and_moment_arm(q)

        forces = self._muscle_equations_from_length(Lm, Lce, a, Lce_dot, constants, model)
        if return_moment_arm:
            return (*forces, moment_arm)
        return forces

    def _muscle_equations_from_length(self, Lm, Lce, a, Lce_dot, constants, model):
        """(F_ce, F_see, F_pee) given muscle-tendon length directly.

        Thelen's curves, split out of `muscle_equations` for the same reason
        `Millard2012`'s is: with Lm an argument the equilibrium residual becomes
        a scalar function of four scalars per muscle, so its Jacobian costs four
        JVPs rather than one reverse pass per muscle. The four curve functions
        are the module-level ones this class already calls, so there is no second
        copy of any equation.
        """
        Fmax = self.muscle_constants["fmax"]
        Lceopt = self.muscle_constants["lceopt"]
        Lslack = self.muscle_constants["lslack"]
        alpha0 = self.muscle_constants["alpha0"]
        vmax = self.muscle_constants["vmax"]
        eps_t0 = self.muscle_constants["eps_t0"]
        eps_m0 = self.muscle_constants["eps_m0"]
        gamma = self.muscle_constants["gamma"]
        kpe = self.muscle_constants["kpe"]
        Af = self.muscle_constants["Af"]
        Flen = self.muscle_constants["Flen"]

        # --- Active force-length: Thelen eq. 4. ---
        F1 = active_force_length(Lce, gamma)

        # --- Force-velocity: Thelen eq. 6, concentric and eccentric branches
        # sharing the same slope at zero velocity. Written with `where` rather
        # than a branch so it stays differentiable under JAX. ---
        F2 = force_velocity(Lce_dot / vmax, Af, Flen)
        F_damp = 1e-3 * Lce_dot

        # --- Passive force-length: Thelen eq. 3. ---
        F_pee = passive_force_length(Lce, kpe, eps_m0)

        # --- Pennation (constant fibre width h = Lceopt sin(alpha0)). ---
        sin_alpha0 = jnp.sin(alpha0)
        sin_alpha = jnp.clip(sin_alpha0 / jnp.maximum(Lce, 0.2), -0.999, 0.999)
        cos_alpha = jnp.sqrt(1.0 - sin_alpha * sin_alpha)

        # --- Tendon: Thelen eq. 8. Exponential toe up to eps_toe, linear beyond,
        # and zero in compression (a tendon cannot push). ---
        Lt = Lm - Lce * Lceopt * cos_alpha
        eps_t = (Lt - Lslack) / Lslack
        F_see = tendon_force(eps_t, eps_t0)

        F_ce = a * F1 * F2 + F_damp

        return Fmax * F_ce * cos_alpha, Fmax * F_see, Fmax * F_pee * cos_alpha
