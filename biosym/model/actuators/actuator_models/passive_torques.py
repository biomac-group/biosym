import jax.numpy as jnp
import numpy as np

from biosym.model.actuators.base_actuator import BaseActuator

JOINT_RANGE_TOL = np.deg2rad(2)  # 2 degrees transition zone for joint limits

# Stand-in for an infinite joint limit. f_plus(q - inf) evaluates inf - inf =
# nan, and nan * 0 is still nan, so a joint with no range used to return nan
# even with zero stiffness. A large finite limit gives the same (zero) torque
# without the nan.
_BIG = 1e6


class PassiveTorques(BaseActuator):
    """
    Passive joint torques, built from the joints list rather than parsed from a
    file. forward() returns a joint-sized torque array (one entry per DOF),
    zero wherever a joint has no passive parameters. model.py sums it with the
    active actuators' arrays.

    Per joint, all optional (a missing key means zero):

        tau = - damping          * qd                          (always)
              - stiffness        * [limit spring beyond range] (original)
              - spring_stiffness * (q - spring_ref)            (opt-in)

    damping : N.m.s/rad
        Resists joint velocity. Zero when the joint is still.
    stiffness : N.m/rad
        Range-limit spring: acts only BEYOND the joint's range, smoothed over
        JOINT_RANGE_TOL. Unchanged from the original behaviour.
    spring_stiffness, spring_ref : N.m/rad and rad
        Linear spring acting throughout the range, pulling the joint toward
        its neutral angle spring_ref. This is what MuJoCo calls joint
        "stiffness"/"springref".

    The in-range spring is opt-in: a model that sets no spring_stiffness traces
    exactly the same expression as before.

    Passive torque is not an actuator state, so effort terms never charge for
    it.
    """

    def __init__(self, joints_dict) -> None:
        self.joints_dict = joints_dict
        self.n_actuators = len(joints_dict)
        self.actuators = {}

        def arr(key, default=0.0):
            return jnp.array([float(ji.get(key, default)) for ji in joints_dict])

        self.damping = arr("damping")
        self.stiffness = arr("stiffness")
        lo = [ji.get("range", [-np.inf, np.inf])[0] for ji in joints_dict]
        hi = [ji.get("range", [-np.inf, np.inf])[1] for ji in joints_dict]
        self.lower_limits = jnp.array(np.nan_to_num(np.asarray(lo, float),
                                                    neginf=-_BIG, posinf=_BIG))
        self.upper_limits = jnp.array(np.nan_to_num(np.asarray(hi, float),
                                                    neginf=-_BIG, posinf=_BIG))

        self.spring_stiffness = arr("spring_stiffness")
        self.spring_ref = arr("spring_ref")
        # Decided once, as a plain Python boolean: forward() only adds the
        # spring to the traced graph when some joint actually uses it.
        self.has_spring = bool(np.any(np.asarray(self.spring_stiffness) != 0))

        # Integer dtype so an EMPTY result (no passive joints) is still a valid
        # index array, not float64.
        self.idx_actuated_joints = jnp.array(
            [i for i, ji in enumerate(joints_dict) if self._is_passive(ji)],
            dtype=jnp.int32,
        )

    @staticmethod
    def _is_passive(ji):
        """True when a joint has any nonzero passive parameter."""
        return (ji.get("damping", 0.0) > 0.0
                or ji.get("stiffness", 0.0) > 0.0
                or ji.get("spring_stiffness", 0.0) != 0.0)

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
        def f_plus(x):
            return 0.5 * (x + jnp.sqrt(x**2 + JOINT_RANGE_TOL**2))

        q = states.q
        qd = states.qd

        # Damping, and the range-limit spring beyond the range (original).
        tau = -self.damping * qd
        tau = tau - self.stiffness * (f_plus(q - self.upper_limits)
                                      - f_plus(self.lower_limits - q))

        # Opt-in spring throughout the range, toward the neutral angle.
        if self.has_spring:
            tau = tau - self.spring_stiffness * (q - self.spring_ref)
        return tau