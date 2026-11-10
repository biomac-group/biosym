import os
from functools import partial

import jax
import jax.numpy as jnp

from biosym.constraints.base_constraint import BaseConstraint


# any constraint needs to be named Constraint, otherwise it will not be found by the OCP class
class Constraint(BaseConstraint):
    """
    The mean velocity of the forward coordinate (``pelvis_tx``) equals the global variable ``speed``.
    """

    #: Coordinate whose average velocity *is* the travel speed, tried in order.
    #: The first is what every 2D gait model here calls it; the rest cover the
    #: 3D models, where the forward translation is not the first coordinate.
    FORWARD_COORDINATE_CANDIDATES = ("pelvis_tx", "pelvis_x", "base_tx")

    def __init__(self, model, settings, args):
        """
        Initialize the SpeedConstraint class with a model and settings.
        """
        self.model = model
        self.settings = settings.copy()
        self.args = args or {}
        self.settings["nvpn"] = len(model.state_vector)
        self.nvar = settings.get("nvar")
        self.forward_idx = self._resolve_forward_coordinate()

    def _resolve_forward_coordinate(self):
        """Index of the coordinate whose mean speed the target speed refers to.

        This used to be hard-wired to coordinate 0. That is right for the 2D gait
        models, whose first coordinate is `pelvis_tx`, and wrong for every 3D one:
        gait3d_pelvis213 starts with `pelvis_rotation` (`pelvis_tx` is coordinate
        3) and Rajagopal2016 with `pelvis_tilt`, so the constraint quietly forced
        a *rotation rate* to equal the walking speed in m/s. Nothing catches that
        -- the constraint is satisfiable, so the solve merely returns a model
        spinning at 1.3 rad/s instead of walking at 1.3 m/s.

        Override with `args: {coordinate: <name>}` on the discretization block.
        """
        names = [n[2:] if n.startswith("q_") else n for n in self.model.coordinates.names]
        requested = self.args.get("coordinate") or self.args.get("speed_coordinate")
        candidates = (requested,) if requested else self.FORWARD_COORDINATE_CANDIDATES
        for candidate in candidates:
            if candidate in names:
                return names.index(candidate)
        if requested:
            raise ValueError(
                f"speed constraint: coordinate '{requested}' is not a coordinate of this "
                f"model. Available: {names}"
            )
        print(
            f"speed constraint: none of {self.FORWARD_COORDINATE_CANDIDATES} is a "
            f"coordinate of this model; falling back to '{names[0]}' (coordinate 0). "
            "Set args: {coordinate: <name>} on the discretization block if that is "
            "not the direction of travel."
        )
        return 0

    def _get_info(self):
        """
        Get information about the dynamics constraint.

        This method can be overridden in subclasses to provide specific information.
        """
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Speed constraint class for biosym constraints.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "nnz": self.get_nnz(),
            "ncons": self.get_n_constraints(),
            # Position of the forward coordinate's *velocity* in a node's
            # flattened state vector: qd starts right after q, so this is
            # n_coordinates + the coordinate's own index.
            "speed_var_idx": self.model.coordinates.n + self.forward_idx,
        }

    def get_confun(self):
        """
        Evaluate the speed constraint function.

        :param states_list: Dictionary containing the current states.
        :return: The speed constraint function.
        """
        return jax.jit(partial(confun, settings=self.settings, info=self._get_info()))

    def get_jacobian(self):
        """
        Get the Jacobian of the dynamics constraint function.

        :param states_list: Dictionary containing the current states.
        :return: The Jacobian of the dynamics constraint function.
        """
        return jax.jit(partial(jacobian, settings=self.settings, info=self._get_info()))

    def get_n_constraints(self):
        """
        Get the number of constraints defined by this dynamics constraint.

        :return: The number of constraints.
        """
        return 1

    def get_nnz(self):
        """
        Get the number of non-zero entries in the Jacobian of the dynamics constraint.

        :return: The number of non-zero entries.
        """
        return self.settings.get("nnodes_dur")


def confun(states_list, globals_dict, settings, info):
    """
    Evaluate the constraint function for adaptive step sizes.
    :param states_list: Dictionary containing the current states.
    :param globals_dict: Dictionary containing global variables (e.g., duration).
    :param settings: Dictionary containing settings for the dynamics constraint.
    :param info: Information about the constraint function.
    :return: The evaluated constraint function.
    """
    # speed_var_idx counts from the start of the node's state vector, qd from the
    # start of the qd block -- so subtracting the number of coordinates converts
    # one to the other. The model is not passed in here, so q's own width is what
    # supplies that count.
    q_len = states_list.q.shape[-1]
    qd_idx = info["speed_var_idx"] - q_len
    return globals_dict.speed - jnp.mean(
        states_list.qd[: settings.get("nnodes_dur") - 1, qd_idx]
    )  # Ensure the sum of step sizes equals the total duration


def jacobian(states_list, globals_dict, settings, info):
    """
    Placeholder for the Jacobian of the constraint function.

    This function should be implemented in subclasses to compute the Jacobian of the dynamics constraints.

    :param states_list: List containing the current states.
    :param settings: Dictionary containing settings for the dynamics constraint.
    :param info: Information about the constraint function.
    :return: The Jacobian of the constraint function.
    """
    nvpn = states_list[0].size()
    nnodes_dur = settings.get("nnodes_dur")
    r = jnp.zeros((info["nnz"],), dtype=int)
    # One column per node, at that node's forward-velocity entry, plus a final
    # column for the global `speed` variable. Globals are laid out (dur, speed, h)
    # after the last node, so speed sits at nnodes_dur * nvpn + 1.
    c = jnp.arange(info["nnz"], dtype=int) * nvpn + info["speed_var_idx"]
    c = c.at[-1].set(nnodes_dur * nvpn + 1)
    d = -jnp.ones((info["nnz"],), dtype=float) / (settings.get("nnodes_dur") - 1)
    d = d.at[-1].set(1.0)  # The last entry corresponds to the total duration constraint
    return r, c, d
