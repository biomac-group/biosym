"""
Helpers for moving between optimization states and full model states.
"""

import jax.numpy as jnp
import numpy as np


def fill_model_states(model, states, qdd=None, tau=None,
                      ext_forces=None, ext_torques=None):
    """Restore the derived state fields that the optimizer leaves as None.

    BiosymModel.opt_states drops qdd, tau, ext_forces and ext_torques, since
    they are computed on the fly rather than being decision variables. Any
    function lambdified over model._symbols -- run["FK"], run["gc_model"],
    run["confun"] -- still expects the full model state vector, so calling one
    on a solution fails with a confusing "missing N positional arguments".

    Inside the OCP this never arises: the dynamics constraint fills those
    fields before the contact model is evaluated. It only bites when
    inspecting a solution afterwards.

    Parameters
    ----------
    model : BiosymModel
    states : States
        Single node or batched over nodes; the batch dimension is preserved.
    qdd, tau, ext_forces, ext_torques : array-like, optional
        Values to insert instead of zeros.

    Returns
    -------
    States
        With every model field populated.

    Examples
    --------
    >>> s = fill_model_states(ocp.model, solution.states)
    >>> forces, moments = ocp.model.run["gc_model"](s, ocp.model.default_constants)
    """
    q = np.asarray(states.q)
    batched = q.ndim > 1
    n_nodes = q.shape[0] if batched else 1

    def _field(given, size):
        if given is None:
            return jnp.zeros((n_nodes, size)) if batched else jnp.zeros(size)
        arr = jnp.asarray(given)
        if batched and arr.ndim == 1:
            arr = jnp.tile(arr[jnp.newaxis, :], (n_nodes, 1))
        return arr

    return states.replace(
        qdd=_field(qdd, model.accs.n),
        tau=_field(tau, model.tau.n),
        ext_forces=_field(ext_forces, model.ext_forces.n),
        ext_torques=_field(ext_torques, model.ext_torques.n),
    )