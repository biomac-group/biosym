import os
from functools import partial

import jax

from biosym.objectives import cot_term


class Objective(cot_term.Objective):
    """
    Mass-specific metabolic cost per distance, ``g * CoT = ((mean_t sum_m Edot_m) / m + 1 W/kg) / speed`` in J/(kg m): the
    cost of transport of `cot_term` without the division by gravity, and without the logarithm or exponent.

    It takes the same options as `cot_term` (``epsilon``, ``epsilon_work``, ``metabolic_model``, ``lengthening_heat``, ``fast_twitch``,
    ``fast_twitch_by_muscle``) and has the same requirements: a periodic problem with a ``speed`` global and a Hill-type muscle model. ``exponent`` is
    fixed to 1.
    """

    def __init__(self, model, settings, **kwargs):
        kwargs = {**kwargs, "exponent": 1.0}
        super().__init__(model, settings, **kwargs)

    def _get_info(self):
        info = super()._get_info()
        info["name"] = os.path.splitext(os.path.basename(__file__))[0]
        info["description"] = "Mass-specific metabolic cost per distance (gravity times cost of transport), J/(kg m)."
        return info

    def _bound(self):
        return partial(objfun, **super()._bound().keywords)

    def get_objfun(self):
        return jax.jit(self._bound())

    def get_gradient(self):
        return jax.jit(jax.grad(self._bound(), argnums=[0, 1]))


def objfun(states, globals_, info, **kwargs):
    """
    Gravity times the cost of transport of a periodic gait.

    Parameters
    ----------
    states : States
        Batched states of all nodes.
    globals_ : Globals
        Provides ``dur`` and ``speed``.
    info : dict
        Scalars of the objective; ``exponent`` must be 1 and ``gravity`` is the norm of the gravity vector.
    **kwargs
        The remaining arguments of `cot_term.objfun` (model, settings, member, mc, idx).

    Returns
    -------
    jax.Array
        Scalar ``g * CoT`` in J/(kg m).
    """
    return cot_term.objfun(states, globals_, info=info, **kwargs) * info["gravity"]
