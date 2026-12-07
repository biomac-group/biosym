"""
Passive joint torques for biosym models whose joint passive properties are not
read from the model file itself (e.g. OpenSim models, where biosym does not
parse CoordinateLimitForce / SpringGeneralizedForce / ExpressionBasedCoordinate-
Force: To be added later). Parameters come from the joints list, which the model 
wrapper YAML fills under `additional_parameters: joints:`. 
Every term is OPT-IN. A joint with no passive keys gets zero torque.
Sign convention: a positive torque drives the coordinate q in its positive
direction, the same convention as the joint's actuator.

THE FIVE TERMS
--------------
All keys are per joint and optional (missing -> 0 / off). Angles in rad,
torques in N.m.

1. Viscous damping                                    key: damping [N.m.s/rad]

       tau_d = - damping * qd

   Acts everywhere in the range. Physically: viscosity of the tissues crossing
   the joint. In practice mostly used to condition the multibody dynamics
   (suppress high-frequency oscillation of light distal segments), and kept
   small so it does not dominate the active torques.

2. Range-limit spring (soft wall beyond the range)    key: stiffness [N.m/rad]

       tau_l = - stiffness * ( f+(q - q_hi) - f+(q_lo - q) )
       f+(x) = 0.5 * (x + sqrt(x^2 + tol^2)),  tol = JOINT_RANGE_TOL

   A smoothed linear spring that engages when q leaves [q_lo, q_hi], the
   joint's `range`. This is the same idea as OpenSim's CoordinateLimitForce
   and the end-of-range moments of gait2d-style models: it stands in for the
   ligaments/bony stops that resist motion past the anatomical limit, and it
   keeps a limit differentiable where hard bounds are not available.

   Because f+ is a smoothed max(0, x), it is not exactly zero inside the range.
   At the limit it gives stiffness * tol/2, and inside it decays roughly as
   stiffness * tol^2 / (4 * distance to the limit). With hard variable bounds
   placed exactly at the range (coordinate_margin_deg = 0), the wall itself is
   never entered and only this small tail acts if the stiffness is set explicitly.

3. Linear spring throughout the range        keys: spring_stiffness [N.m/rad],
                                                    spring_ref [rad]

       tau_s = - spring_stiffness * (q - spring_ref)

   Equivalent to MuJoCo's joint `stiffness`/`springref` and OpenSim's
   SpringGeneralizedForce. Not a tissue model: it is a linearisation of the
   passive moment about spring_ref, valid only near that angle. Useful for
   parity with MuJoCo models, as a weak postural regulariser, or when a
   measured quasi-linear passive stiffness about a neutral angle is available.
   It defines a preferred posture that is free (not charged by effort terms),
   so large values let the optimiser lean on it.

4. Double-exponential passive moment (inside the range, rising toward the
   limits). Keys:
       exp_moment        [N.m]  moment at the reference angle, both sides
       exp_width         [rad]  e-folding angle, both sides (default 0.1)
       exp_moment_lower / exp_moment_upper   per-side overrides
       exp_width_lower  / exp_width_upper    per-side overrides
       exp_angle_lower  / exp_angle_upper    reference angles; default = the
                                             joint's range limits

       tau_e = M_lo * exp((a_lo - q) / w_lo) - M_hi * exp((q - a_hi) / w_hi)

   The standard shape of measured passive joint moments (e.g. Riener & Edrich
   1999; Silder et al. 2007): negligible through the mid-range, rising
   exponentially toward each anatomical limit. M is the passive moment at the
   reference angle, and the moment falls by a factor e for every w rad moved
   back into the range. It is the same family as Riener & Edrich's
   exp(k1 + k2*q) - exp(k3 + k4*q) with k2 = -1/w_lo, k1 = ln(M_lo) + a_lo/w_lo,
   k4 = 1/w_hi, k3 = ln(M_hi) - a_hi/w_hi, in an easier-to-set parameterisation.
   In a torque-driven model this lumps the passive muscle-tendon and ligament
   contributions; in a muscle-driven model muscles already carry their own
   passive force and this term would represent the remaining tissues only.
   Biarticular coupling (e.g. knee angle changing the passive hip moment) is
   not represented.

5. Quadratic range wall (BioMAC-Sim-Toolbox form)    keys: limit_quadratic [N.m/rad^2],
                                                          passive_lower, passive_upper [rad]

       tau_q = K2 * max(p_lo - q, 0)^2 - K2 * max(q - p_hi, 0)^2

   Exactly zero inside [p_lo, p_hi] and quadratic beyond, as in the toolbox's
   gait3d C code (stiffness_K2 = 5000 N.m/rad^2). The passive range defaults to
   the joint's `range`, but the toolbox uses the narrower ranges its muscle paths
   were fitted on (e.g. ankle +-38 deg against the .osim +-90 deg), so they can be
   given separately. Unlike term 2 it has no tail inside the range and is much
   softer just past the limit. Combine it with `spring_stiffness` / `spring_ref`
   (the toolbox K1 term about its neutral angle) and `damping`; leave
   `stiffness` unset on the joint or term 2 is added on top.

Passive torque is not an actuator state, so effort terms never charge for it.
Use `components()` to inspect each term separately.
"""

import jax.numpy as jnp
import numpy as np

from biosym.model.actuators.base_actuator import BaseActuator

JOINT_RANGE_TOL = np.deg2rad(2)  # 2 degrees transition zone for joint limits

# Stand-in for an infinite joint limit. f_plus(q - inf) evaluates inf - inf =
# nan, and nan * 0 is still nan, so a joint with no range used to return nan
# even with zero stiffness. A large finite limit gives the same (zero) torque
# without the nan.
_BIG = 1e6

# Default e-folding width of the exponential term, used when exp_moment is set
# but no width is given.
DEFAULT_EXP_WIDTH = 0.1  # rad, ~5.7 deg

# Cap on the exponent of the exponential term. exp(30) ~ 1e13, far beyond any
# physical moment, but it stops an iterate far outside the range from
# overflowing to inf and poisoning the derivatives with nan.
_EXP_ARG_MAX = 30.0

# Every key this class understands. Anything else in a joint entry is ignored
# here (other parts of biosym may use it), but a misspelt passive key is
# caught by _check_keys below.
_PASSIVE_KEYS = (
    "damping", "stiffness", "spring_stiffness", "spring_ref",
    "exp_moment", "exp_width",
    "exp_moment_lower", "exp_moment_upper",
    "exp_width_lower", "exp_width_upper",
    "exp_angle_lower", "exp_angle_upper",
    "limit_quadratic", "passive_lower", "passive_upper",
)


class PassiveTorques(BaseActuator):
    """
    Passive joint torques, built from the joints list rather than parsed from a
    file. forward() returns a joint-sized torque array (one entry per DOF),
    zero wherever a joint has no passive parameters. model.py sums it with the
    active actuators' arrays. See the module docstring for the terms.
    """

    def __init__(self, joints_dict) -> None:
        self.joints_dict = joints_dict
        self.n_actuators = len(joints_dict)
        self.actuators = {}
        self._check_keys(joints_dict)

        def arr(key, default=0.0):
            return jnp.array([float(ji.get(key, default)) for ji in joints_dict])

        # ---- limits (shared by terms 2 and 4)
        lo = [ji.get("range", [-np.inf, np.inf])[0] for ji in joints_dict]
        hi = [ji.get("range", [-np.inf, np.inf])[1] for ji in joints_dict]
        self.lower_limits = jnp.array(np.nan_to_num(np.asarray(lo, float),
                                                    neginf=-_BIG, posinf=_BIG))
        self.upper_limits = jnp.array(np.nan_to_num(np.asarray(hi, float),
                                                    neginf=-_BIG, posinf=_BIG))

        # ---- term 1 and 2
        self.damping = arr("damping")
        self.stiffness = arr("stiffness")

        # ---- term 5: quadratic wall (opt-in), on its own passive range
        self.limit_quadratic = arr("limit_quadratic")
        self.has_quadratic = bool(np.any(np.asarray(self.limit_quadratic) != 0))
        self.passive_lower = jnp.array([float(ji.get("passive_lower", l)) for ji, l in
                                        zip(joints_dict, np.asarray(self.lower_limits))])
        self.passive_upper = jnp.array([float(ji.get("passive_upper", h)) for ji, h in
                                        zip(joints_dict, np.asarray(self.upper_limits))])

        # ---- term 3: linear spring through the range (opt-in)
        self.spring_stiffness = arr("spring_stiffness")
        self.spring_ref = arr("spring_ref")
        # Decided once, as plain Python booleans: forward() only adds an
        # optional term to the traced graph when some joint actually uses it.
        self.has_spring = bool(np.any(np.asarray(self.spring_stiffness) != 0))

        # ---- term 4: double exponential inside the range (opt-in)
        m_lo, m_hi, w_lo, w_hi, a_lo, a_hi = [], [], [], [], [], []
        for ji, l, h in zip(joints_dict, np.asarray(self.lower_limits),
                            np.asarray(self.upper_limits)):
            m = float(ji.get("exp_moment", 0.0))
            w = float(ji.get("exp_width", DEFAULT_EXP_WIDTH))
            m_lo.append(float(ji.get("exp_moment_lower", m)))
            m_hi.append(float(ji.get("exp_moment_upper", m)))
            w_lo.append(float(ji.get("exp_width_lower", w)))
            w_hi.append(float(ji.get("exp_width_upper", w)))
            a_lo.append(float(ji.get("exp_angle_lower", l)))
            a_hi.append(float(ji.get("exp_angle_upper", h)))
            name = ji.get("name", "?")
            if min(w_lo[-1], w_hi[-1]) <= 0:
                raise ValueError(f"PassiveTorques: joint '{name}' has a "
                                 "non-positive exp_width.")
            if min(m_lo[-1], m_hi[-1]) < 0:
                raise ValueError(f"PassiveTorques: joint '{name}' has a "
                                 "negative exp_moment; the sign is built in.")
            if (m_lo[-1] > 0 or m_hi[-1] > 0) and not (
                    abs(a_lo[-1]) < _BIG and abs(a_hi[-1]) < _BIG):
                # A side with no finite reference angle contributes exactly
                # zero, which is almost certainly not what was intended.
                raise ValueError(f"PassiveTorques: joint '{name}' sets "
                                 "exp_moment but has no finite range and no "
                                 "exp_angle_lower/upper.")
        self.exp_moment_lower = jnp.array(m_lo)
        self.exp_moment_upper = jnp.array(m_hi)
        self.exp_width_lower = jnp.array(w_lo)
        self.exp_width_upper = jnp.array(w_hi)
        self.exp_angle_lower = jnp.array(a_lo)
        self.exp_angle_upper = jnp.array(a_hi)
        self.has_exp = bool(np.any(np.asarray(m_lo) > 0)
                            or np.any(np.asarray(m_hi) > 0))

        # Integer dtype so an EMPTY result (no passive joints) is still a valid
        # index array, not float64.
        self.idx_actuated_joints = jnp.array(
            [i for i, ji in enumerate(joints_dict) if self._is_passive(ji)],
            dtype=jnp.int32,
        )

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _check_keys(joints_dict):
        """Reject near-miss passive keys ('spring_stifness', 'exp_moments')."""
        for ji in joints_dict:
            for k in ji:
                if (k.startswith(("exp_", "spring_")) or "damp" in k
                        or "stiff" in k) and k not in _PASSIVE_KEYS:
                    raise ValueError(
                        f"PassiveTorques: unknown key '{k}' on joint "
                        f"'{ji.get('name', '?')}'. Known passive keys: "
                        f"{', '.join(_PASSIVE_KEYS)}.")

    @staticmethod
    def _is_passive(ji):
        """True when a joint has any nonzero passive parameter."""
        return (ji.get("damping", 0.0) > 0.0
                or ji.get("stiffness", 0.0) > 0.0
                or ji.get("spring_stiffness", 0.0) != 0.0
                or ji.get("limit_quadratic", 0.0) > 0.0
                or any(ji.get(k, 0.0) > 0.0 for k in
                       ("exp_moment", "exp_moment_lower", "exp_moment_upper")))

    @staticmethod
    def _f_plus(x):
        return 0.5 * (x + jnp.sqrt(x**2 + JOINT_RANGE_TOL**2))

    # ------------------------------------------------------------ the terms
    def _damping_term(self, qd):
        return -self.damping * qd

    def _limit_term(self, q):
        return -self.stiffness * (self._f_plus(q - self.upper_limits)
                                  - self._f_plus(self.lower_limits - q))

    def _spring_term(self, q):
        return -self.spring_stiffness * (q - self.spring_ref)

    def _quadratic_term(self, q):
        return self.limit_quadratic * (jnp.maximum(self.passive_lower - q, 0.0) ** 2
                                       - jnp.maximum(q - self.passive_upper, 0.0) ** 2)

    def _exp_term(self, q):
        arg_lo = jnp.minimum((self.exp_angle_lower - q) / self.exp_width_lower,
                             _EXP_ARG_MAX)
        arg_hi = jnp.minimum((q - self.exp_angle_upper) / self.exp_width_upper,
                             _EXP_ARG_MAX)
        return (self.exp_moment_lower * jnp.exp(arg_lo)
                - self.exp_moment_upper * jnp.exp(arg_hi))

    # ------------------------------------------------------------ interface
    def get_n_actuators(self):
        return self.n_actuators

    def reset(self) -> None:
        """Resets the actuator behaviour."""

    def get_n_states(self) -> int:
        return 0

    def get_n_constants(self) -> int:
        return 0

    def get_actuated_joints(self):
        """Joints that actually have passive behaviour."""
        return [ji["name"] for ji in self.joints_dict if self._is_passive(ji)]

    def forward(self, states, constants, model, states_prev=None, h=None):
        # states_prev/h: unused, see CoordinateActuator.forward.
        q = states.q
        qd = states.qd

        # Terms 1 and 2, in the original order, so an old model traces the
        # identical expression.
        tau = -self.damping * qd
        tau = tau - self.stiffness * (self._f_plus(q - self.upper_limits)
                                      - self._f_plus(self.lower_limits - q))

        # Opt-in terms.
        if self.has_spring:
            tau = tau + self._spring_term(q)
        if self.has_exp:
            tau = tau + self._exp_term(q)
        if self.has_quadratic:
            tau = tau + self._quadratic_term(q)
        return tau

    def components(self, states, constants=None, model=None):
        """Each term separately, as joint-sized arrays keyed by name.

        Always returns all five keys (zeros for terms not in use), so callers
        can tabulate without checking which are active. Their sum equals
        forward(). Intended for reporting, not for use inside the dynamics.
        """
        q = states.q
        qd = states.qd
        zeros = jnp.zeros_like(q)
        return {
            "damping": self._damping_term(qd),
            "limit": self._limit_term(q),
            "spring": self._spring_term(q) if self.has_spring else zeros,
            "exp": self._exp_term(q) if self.has_exp else zeros,
            "quadratic": self._quadratic_term(q) if self.has_quadratic else zeros,
        }