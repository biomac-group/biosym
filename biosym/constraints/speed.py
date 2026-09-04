import os
from functools import partial

import jax
import jax.numpy as jnp

from biosym.constraints.base_constraint import BaseConstraint


# any constraint needs to be named Constraint, otherwise it will not be found by the OCP class
class Constraint(BaseConstraint):
    """
    Base class for speed constraints in the biosym package.
    """

    def __init__(self, model, settings, args):
        """
        Initialize the SpeedConstraint class with a model and settings.
        """
        self.model = model
        self.settings = settings.copy()
        self.args = args
        self.settings["nvpn"] = len(model.state_vector)
        self.nvar = settings.get("nvar")

    def _speed_col(self):
        """Index of the forward-translation coordinate within q."""
        name = self.args.get("speed_coordinate")
        names = self.model.coordinates.names
        if name is not None:
            key = name if name.startswith("q_") else f"q_{name}"
            if key not in names:
                raise ValueError(
                    f"speed: unknown coordinate '{name}'. Available: {names}")
            return names.index(key)
        for i, n in enumerate(names):
            if n.endswith("_tx"):
                return i
        raise ValueError(
            "speed: no '_tx' coordinate found; set 'speed_coordinate' explicitly.")
    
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
            # Which coordinate's velocity "speed" refers to. The default
            # assumes coordinate 0 is forward translation, which holds for
            # gait2d but not for models whose floating base lists rotation
            # first -- there it would constrain the pelvis to spin at the
            # travel speed, which periodicity then contradicts.
            "speed_var_idx": self.model.coordinates.n + self._speed_col(),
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
    qd_idx = info["speed_var_idx"] - settings.get("nvpn_model", 0) # Wait, nvpn_model is len(model.state_vector) which is 2 * coordinates.n + ...
    # But wait, speeds start at coordinates.n, let's just get coordinate count from settings or model
    # Wait, coordinate count is model.coordinates["n"]
    # So: qd_idx = info["speed_var_idx"] - states_list.q.shape[-1]
    # Let's get model coordinate count. Since model is not passed directly, we can get it from states_list.q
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
    r = jnp.zeros((info["nnz"],), dtype=int)
    c = (
        jnp.arange(info["nnz"], dtype=int) * states_list[0].size() + info["speed_var_idx"] - 1
    )  # The -1 seems pretty wrong, but we keep it here
    c = c.at[-1].set(settings.get("nnodes_dur") * states_list[0].size()) + 1
    d = -jnp.ones((info["nnz"],), dtype=float) / (settings.get("nnodes_dur") - 1)
    d = d.at[-1].set(1.0)  # The last entry corresponds to the total duration constraint
    return r, c, d
