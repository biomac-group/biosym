import os
from functools import partial

import re

import jax
import jax.numpy as jnp

from biosym.constraints.base_constraint import BaseConstraint


# any constraint needs to be named Constraint, otherwise it will not be found by the OCP class
class Constraint(BaseConstraint):
    """
    Base class for periodicity constraints in the biosym package.
    """

    def __init__(self, model, settings, args):
        """
        Initialize the PeriodicityConstraint class with a model and settings.
        """
        self.model = model
        self.settings = settings.copy()
        self.args = args
        self.settings["nvpn"] = model.opt_states.size()
        self.nvar = settings.get("nvar")

        # We exclude certain dimensions from the periodicity constraint
        self.exclude_dims = self.args.get("exclude", [])
        self.dims = jnp.array([i for i in range(self.settings['nvpn']) if i not in self.exclude_dims])

        if args.get("symmetry", False):
            self.id_symmetry = jnp.array(get_symmetry_indices(self.model))
        else:
            self.id_symmetry = jnp.arange(self.settings["nvpn"])

        self.adaptive_h = settings.get("adaptive_h", False)

    def _get_info(self):
        """
        Get information about the periodicity constraint.

        This method can be overridden in subclasses to provide specific information.
        """
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Periodicity constraint class for biosym constraints.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "nnz": self.get_nnz(),
            "ncons": self.get_n_constraints(),
        }

    def get_confun(self):
        """
        Evaluate the dynamics constraint function.

        :param states_list: Dictionary containing the current states.
        :return: The dynamics constraint function.
        """
        return jax.jit(partial(confun, dims=self.dims, id_symmetry=self.id_symmetry))

    def get_jacobian(self):
        """
        Get the Jacobian of the dynamics constraint function.

        :param states_list: Dictionary containing the current states.
        :return: The Jacobian of the dynamics constraint function.
        """
        return jax.jit(
            partial(
                jacobian_per,
                dims=self.dims,
                id_symmetry=self.id_symmetry,
                nnodes_dur=self.settings["nnodes_dur"],
                settings=self.settings,
            )
        )

    def get_n_constraints(self):
        """
        Get the number of constraints defined by this dynamics constraint.

        :return: The number of constraints.
        """
        return len(self.dims)  # One constraint for each dimension that is not excluded

    def get_nnz(self):
        """
        Get the number of non-zero entries in the Jacobian of the dynamics constraint.

        :return: The number of non-zero entries.
        """
        return (
            2 * self.get_n_constraints()
        )  # Each constraint has two non-zero entries (start and end of the periodicity)


def confun(states_list, _, dims, id_symmetry):
    """
    Evaluate the constraint function for adaptive step sizes.
    :param states_list: Dictionary containing the current states.
    :param globals_dict: Dictionary containing global variables (e.g., duration).
    :param settings: Dictionary containing settings for the dynamics constraint.
    :param info: Information about the constraint function.
    :return: The evaluated constraint function.
    """
    return (
        states_list[0].flatten()[dims] - states_list[-1].flatten()[id_symmetry][dims]
    )  # Example: periodicity constraint between first and last state


def jacobian_per(states_list, _, dims, id_symmetry, nnodes_dur, settings):
    """
    Placeholder for the Jacobian of the constraint function.

    This function should be implemented in subclasses to compute the Jacobian of the dynamics constraints.

    :param states_list: List containing the current states.
    :param settings: Dictionary containing settings for the dynamics constraint.
    :param info: Information about the constraint function.
    :return: The Jacobian of the constraint function.
    """
    r = jnp.tile(jnp.arange(len(dims), dtype=int), 2)
    c = jnp.concatenate(
        (
            jnp.array(dims, dtype=int),
            id_symmetry[dims] + states_list[0].size() * (nnodes_dur - 1),
        )
    )
    d = jnp.concatenate((jnp.ones(len(dims), dtype=float), -jnp.ones(len(dims), dtype=float)))
    return r, c, d


# Coordinates whose sign flips when a pose is mirrored left-right: the frontal
# and transverse ones. A model with any of these cannot be mirrored by permuting
# the left and right entries alone -- see _warn_if_mirror_needs_sign_flips.
_SIGN_FLIPPING_ON_MIRROR = (
    "pelvis_list", "pelvis_obliquity", "pelvis_rotation", "pelvis_tz",
    "hip_adduction", "hip_rotation", "lumbar_bending", "lumbar_rotation",
    "subtalar_angle", "arm_add", "arm_rot",
)


def _warn_if_mirror_needs_sign_flips(names):
    """Warn when `symmetry: true` is being asked of a model it cannot describe.

    The symmetric-periodicity map below is a pure *permutation*: it swaps each
    `_l` entry with its `_r` partner and leaves everything else alone. For a
    planar model that is the whole of left-right mirroring, which is why the 2D
    gait problems use it. In 3D it is not: mirroring also negates every frontal
    and transverse coordinate (a 5 deg pelvic list to the left becomes 5 deg to
    the *right*, i.e. -5), and a coordinate with no left/right partner at all --
    `pelvis_rotation`, `lumbar_bending` -- maps to *minus itself*, not to itself.

    Without this warning the failure is silent and expensive: the constraint is
    perfectly satisfiable, so IPOPT simply converges to a half-cycle that is not
    the mirror of the other half, and the resulting "gait" is asymmetric in the
    frontal plane with nothing anywhere reporting a problem. Use full-cycle
    periodicity (`symmetry: false`) on 3D models until the sign flips are
    implemented.
    """
    affected = sorted({
        stem for stem in _SIGN_FLIPPING_ON_MIRROR
        if any(stem in name for name in names)
    })
    if affected:
        print(
            "periodicity WARNING: 'symmetry: true' mirrors left and right by "
            "permutation only, but this model has coordinates whose sign must also "
            f"flip when mirrored: {affected}. The constraint will still solve -- to a "
            "half-cycle that is not actually the mirror of the other half. Use "
            "'symmetry: false' (a full gait cycle) on 3D models."
        )


_SIDE_TOKEN = re.compile(r"_([lr])(?=_|$)")


def _mirror_name(name):
    """
    Name of the left/right counterpart of a state, or None when it has no side.

    The side is the last ``_l`` / ``_r`` token that ends the name or is followed
    by another ``_``. Matching a bare ``"_l" in name`` would also hit stems such
    as ``vas_lat``, ``lat_gas``, ``add_long`` and ``per_long``, and miss their
    counterpart.

    Parameters
    ----------
    name : str
        State name, e.g. ``"Lce_vas_lat_r"`` or ``"q_hip_flexion_l"``.

    Returns
    -------
    str or None
        The name with that token swapped, or None if there is none.
    """
    matches = list(_SIDE_TOKEN.finditer(name))
    if not matches:
        return None
    m = matches[-1]
    swapped = "r" if m.group(1) == "l" else "l"
    return name[: m.start()] + "_" + swapped + name[m.end():]


def get_symmetry_indices(model):
    index_map = {}
    used = set()
    # Reduced per-node layout: q, qd, gc_model, actuator_model (qdd/tau/
    # ext_forces/ext_torques are derived, not part of the optimization vector).
    names = model.coordinates.names + model.speeds.names
    if model.contact_model.get_n_states() > 0:
        names = names + model.contact_model.state_vector
    if model.actuator_model.get_n_states() > 0:
        names = names + model.actuator_model.state_vector
    _warn_if_mirror_needs_sign_flips(names)
    for i, name in enumerate(names):
        if i in used:
            continue
        mirror_name = _mirror_name(name)
        if mirror_name is not None and mirror_name in names:
            j = names.index(mirror_name)
            index_map[i] = j
            index_map[j] = i
            used.add(i)
            used.add(j)
        else:
            index_map[i] = i

    return [index_map[i] for i in range(len(names))]
