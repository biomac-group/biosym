import jax.numpy as jnp

from .millard2012 import Millard2012

# De Groote, Kinney, Rao, Fregly (2016), "Evaluation of direct collocation optimal control problem
# formulations for solving the muscle redundancy problem", Ann. Biomed. Eng. 44(10), appendix.
# The curves are smooth (no branches, no clamps) so that gradient-based solvers see well-behaved
# derivatives; OpenSim ships the same curves as DeGrooteFregly2016Muscle.

# Active force-length: sum of three Gaussians, exp(-0.5 (l - b2)^2 / (b3 + b4 l)^2) weighted by b1.
_B = (
    (0.815, 1.055, 0.162, 0.063),
    (0.433, 0.717, -0.030, 0.200),
    (0.100, 1.000, 0.353553390593, 0.0),
)
# Force-velocity: f_v(v) = d1 asinh(d2 v + d3) + d4, v = fibre velocity / vmax (shortening negative).
_D = (-0.318, -8.149, -0.374, 0.886)
# Tendon: f_T(t) = c1 exp(kT (t - c2)) - c3, t = tendon length / slack length.
_C1, _C2, _C3 = 0.200, 0.995, 0.250
# Passive fibre force: (exp(kpe (l - 1) / e0) - 1) / (exp(kpe) - 1).
_DEFAULT_KPE = 4.0
_DEFAULT_E0 = 0.6
_DEFAULT_TENDON_STRAIN = 0.049       # tendon strain at one normalised force
_FIBRE_DAMPING = 1e-3                # force per fibre velocity [Fmax / (lopt/s)], as in the BioMAC toolbox

# The exponentials are capped so a wild iterate (a tendon stretched by several times its length) gives a
# huge but finite force instead of inf, whose derivative would be NaN. exp(50) ~ 5e21.
_EXP_CAP = 50.0


def active_force_length(Lce_norm):
    """De Groote active force-length multiplier at normalised fibre length (sum of three Gaussians)."""
    total = 0.0
    for b1, b2, b3, b4 in _B:
        total = total + b1 * jnp.exp(-0.5 * (Lce_norm - b2) ** 2 / (b3 + b4 * Lce_norm) ** 2)
    return total


def passive_force_length(Lce_norm, kpe=_DEFAULT_KPE, e0=_DEFAULT_E0):
    """De Groote passive fibre force, normalised by Fmax; smooth, zero at optimal length, slightly
    negative below it."""
    arg = jnp.minimum(kpe * (Lce_norm - 1.0) / e0, _EXP_CAP)
    return (jnp.exp(arg) - 1.0) / (jnp.exp(kpe) - 1.0)


def force_velocity(v_norm):
    """De Groote force-velocity multiplier; ``v_norm`` is the fibre velocity over vmax (shortening < 0).

    Smooth through zero velocity (value 1.002, slope the same on both sides), about 0.015 at v = -1 and
    1.79 at v = +1.
    """
    d1, d2, d3, d4 = _D
    return d1 * jnp.arcsinh(d2 * v_norm + d3) + d4


def tendon_kT(eps_t0):
    """Exponent of the tendon curve that gives one normalised force at tendon strain ``eps_t0``."""
    return jnp.log((1.0 + _C3) / _C1) / (1.0 + eps_t0 - _C2)


def tendon_force(Lt_norm, eps_t0=_DEFAULT_TENDON_STRAIN):
    """De Groote tendon force, normalised by Fmax, at tendon length over slack length.

    Smooth; about -0.012 at slack length and zero at 1.0014, so a muscle at rest keeps its tendon
    very slightly stretched.
    """
    arg = jnp.minimum(tendon_kT(eps_t0) * (Lt_norm - _C2), _EXP_CAP)
    return _C1 * jnp.exp(arg) - _C3


class DeGroote2016(Millard2012):
    """
    De Groote et al. (2016) muscle: the Hill-type model with curves designed for direct collocation.

    Subclasses `Millard2012` for everything structural, exactly as `Thelen2003` does (the
    [Lce, a, e] state layout, activation dynamics, the fitted muscle-tendon path polynomials, the
    collocation constraint and Jacobian machinery, the pennation model); only
    `_muscle_equations_from_length` differs. All curves are smooth: no branch at zero fibre velocity
    (Thelen's force-velocity has a 2:1 slope jump there), no zero-clamped passive and tendon curves,
    and an asinh force-velocity curve that is also invertible.

    Per-muscle parameters read from the OpenSim file: `FmaxTendonStrain` (sets the tendon exponent),
    `FmaxMuscleStrain` (passive fibre strain at Fmax), `KshapePassive` and `max_contraction_velocity`.
    Thelen's `Af`, `Flen` and `KshapeActive` do not exist in this model (its force-velocity and active
    force-length curves are fixed); `KshapeActive` is kept as `gamma` only because the Bhargava cost
    uses it for its isometric force-length factor.
    """

    def __init__(self, muscle_dicts, joint_names) -> None:
        super().__init__(muscle_dicts, joint_names)

        def _column(key, default):
            return jnp.array(
                [float(m["parameters"].get(key, default)) for m in muscle_dicts], dtype=float
            )[:, jnp.newaxis]

        self.muscle_constants.update({
            "eps_t0": _column("FmaxTendonStrain", _DEFAULT_TENDON_STRAIN),
            "eps_m0": _column("FmaxMuscleStrain", _DEFAULT_E0),
            "kpe": _column("KshapePassive", _DEFAULT_KPE),
            "gamma": _column("KshapeActive", 0.45),
            "vmax": _column("max_contraction_velocity", 10.0),
        })

    def muscle_equations(self, states, L_ce_dot, constants, model, return_moment_arm=False):
        """(F_ce, F_see, F_pee) in newtons; same calling convention as `Thelen2003.muscle_equations`."""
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
        """(F_ce, F_see, F_pee) given the muscle-tendon length, as `Thelen2003` does."""
        Fmax = self.muscle_constants["fmax"]
        Lceopt = self.muscle_constants["lceopt"]
        Lslack = self.muscle_constants["lslack"]
        alpha0 = self.muscle_constants["alpha0"]
        vmax = self.muscle_constants["vmax"]
        eps_t0 = self.muscle_constants["eps_t0"]
        eps_m0 = self.muscle_constants["eps_m0"]
        kpe = self.muscle_constants["kpe"]

        F1 = active_force_length(Lce)
        F2 = force_velocity(Lce_dot / vmax)
        F_pee = passive_force_length(Lce, kpe, eps_m0)

        sin_alpha0 = jnp.sin(alpha0)
        sin_alpha = jnp.clip(sin_alpha0 / jnp.maximum(Lce, 0.2), -0.999, 0.999)
        cos_alpha = jnp.sqrt(1.0 - sin_alpha * sin_alpha)

        Lt = Lm - Lce * Lceopt * cos_alpha
        F_see = tendon_force(Lt / Lslack, eps_t0)

        F_ce = a * F1 * F2 + _FIBRE_DAMPING * Lce_dot
        return Fmax * F_ce * cos_alpha, Fmax * F_see, Fmax * F_pee * cos_alpha
