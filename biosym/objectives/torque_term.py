import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives.base_objective import BaseObjective


class Objective(BaseObjective):
    """
    Joint torques: the mean over the nodes of the torques raised to ``exponent`` (default 2), scaled by
    ``tau_scale`` (default: body weight times a characteristic length).
    """

    def __init__(self, model, settings, **kwargs):
        """
        Set up the term from the model and the settings.

        :param model: biosym model object representing the system to be controlled.
        :param settings: Dictionary containing settings for the objective function.
        :param tau_scale: Torque that divides the torques. Default: body weight times a characteristic length.
        :param exponent: Exponent of the torques. Default 2.
        :param speedweighting: Divide the cost by ``speed`` to the power of ``exponent``. Default False.
        """
        self.model = model
        self.settings = settings

        tau_scale = kwargs.get("tau_scale", None)
        if tau_scale is None:
            g_mag = float(np.abs(model.default_constants.g).max())
            body_weight = float(np.sum(model.default_constants.mass) * g_mag)
            char_length = float(
                np.max(np.abs(model.default_constants.offset).reshape(-1, 3).sum(axis=1))
            )
            tau_scale = body_weight * char_length
        self.tau_scale = float(tau_scale) if tau_scale > 0 else 1.0

        if "exponent" in kwargs:
            self.exponent = kwargs["exponent"]
        else:
            self.exponent = 2

        self.speedweighting = kwargs.get("speedweighting", False)

    def _get_info(self):
        """
        Get information about the objective function.
        This method can be overridden in subclasses to provide specific information.
        """
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Objective term for minimizing torques.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "idx_int_forces": self.model.tau.combined_idx,
            "n_int_forces": self.model.tau.n,
            "exponent": self.exponent,
            "speedweighting": self.speedweighting,
            "tau_scale": self.tau_scale
        }

    def get_objfun(self):
        """:return: The objective function."""
        fun = partial(objfun, settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_gradient(self):
        """:return: The gradient of the objective function."""
        fun = partial(objfun, settings=self.settings, info=self._get_info())
        return jax.jit(jax.grad(fun, argnums=[0, 1]))


def objfun(states_list, globals_dict, settings, info):
    s = states_list.states if hasattr(states_list, "states") else states_list

    # tau holds the internal joint torques directly (one per actuated joint).
    # Take all nodes' tau.
    tau = s.tau[: settings["nnodes"]] / info["tau_scale"]   # shape (nnodes, tau.n)

    # The nnodes normalisation must happen after the sum and power, not before:
    # dividing tau by nnodes first would raise nnodes to the exponent's power
    # too. The same argument is why `dur` is not folded in at all -- doing so
    # would put dur^exponent into the total cost and reward shrinking it.
    output = jnp.sum(jnp.abs(jnp.power(tau, info["exponent"]))) / settings["nnodes"]

    if globals_dict is not None and info["speedweighting"]:
        # Normalise the already-summed cost, not the per-node forces.
        output = output / jnp.power(globals_dict.speed, info["exponent"])
    return output