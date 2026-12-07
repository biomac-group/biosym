import os
from functools import partial

import re

import jax
import numpy as np
import jax.numpy as jnp

from biosym.constraints.base_constraint import BaseConstraint


# any constraint needs to be named Constraint, otherwise it will not be found by the OCP class
class Constraint(BaseConstraint):
    """
    Closes the cycle: the extra last node equals the first node. With ``symmetry: true`` it equals the left/right mirror
    image of the first node (a half cycle). ``exclude`` lists states that are left free, for example the forward
    translation of the pelvis.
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
            self.sign = jnp.array(get_symmetry_signs(self.model, args.get("mirror_negate")))
            if args.get("mirror_negate") is None:
                _warn_if_mirror_needs_sign_flips(_state_names(self.model))
        else:
            self.id_symmetry = jnp.arange(self.settings["nvpn"])
            self.sign = jnp.ones(self.settings["nvpn"])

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
        return jax.jit(partial(confun, dims=self.dims, id_symmetry=self.id_symmetry, sign=self.sign))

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
                sign=self.sign,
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


def confun(states_list, _, dims, id_symmetry, sign):
    """
    Evaluate the constraint function for adaptive step sizes.
    :param states_list: Dictionary containing the current states.
    :param globals_dict: Dictionary containing global variables (e.g., duration).
    :param settings: Dictionary containing settings for the dynamics constraint.
    :param info: Information about the constraint function.
    :return: The evaluated constraint function.
    """
    # first node = mirror of the last node: left/right permutation, times the sign of each entry
    return states_list[0].flatten()[dims] - (sign * states_list[-1].flatten()[id_symmetry])[dims]


def jacobian_per(states_list, _, dims, id_symmetry, sign, nnodes_dur, settings):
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
    d = jnp.concatenate((jnp.ones(len(dims), dtype=float), -sign[dims].astype(float)))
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


def _state_names(model):
    """Names of the per-node optimisation variables, in the order of the node vector."""
    names = model.coordinates.names + model.speeds.names
    contact = getattr(model, "contact_model", None)
    if contact is not None and contact.get_n_states() > 0:
        names = names + contact.state_vector
    actuators = getattr(model, "actuator_model", None)
    if actuators is not None and actuators.get_n_states() > 0:
        names = names + actuators.state_vector
    return names


def get_symmetry_indices(model):
    index_map = {}
    used = set()
    # Reduced per-node layout: q, qd, gc_model, actuator_model (qdd/tau/
    # ext_forces/ext_torques are derived, not part of the optimization vector).
    names = _state_names(model)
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


def get_symmetry_signs(model, negate=None):
    """
    Sign of each per-node variable under the left/right mirror.

    The mirror of a gait state is a left/right permutation (``get_symmetry_indices``)
    times a sign per entry. For OpenSim-style gait models, whose left joint axes are
    already defined mirrored, the paired coordinates keep their sign; what flips are
    the unpaired frontal and transverse ones. Which ones those are depends on the model,
    so they are given by name; :func:`mirror_pose_error` checks a choice against the
    model's own forward kinematics.

    Parameters
    ----------
    model : BiosymModel
    negate : iterable of str, optional
        Coordinate names (with or without the ``q_`` prefix) that change sign under the
        mirror. Their velocities flip with them.

    Returns
    -------
    numpy.ndarray
        ``(nvpn,)`` array of +1 / -1 over the node vector (q, qd, contact states, actuator states).
    """
    names = _state_names(model)
    flip = {str(n).removeprefix("q_") for n in (negate or [])}
    known = {str(n).removeprefix("q_") for n in model.coordinates.names}
    unknown = flip - known
    if unknown:
        raise ValueError(f"mirror_negate: not coordinates of this model: {sorted(unknown)}")
    sign = np.ones(len(names))
    for i, name in enumerate(names):
        stem = name.removeprefix("q_").removeprefix("qd_")
        if (name.startswith("q_") or name.startswith("qd_")) and stem in flip:
            sign[i] = -1.0
        elif name.startswith("gc_") and name.endswith(("_Fz", "_Mx", "_My", "_Rz")):
            # contact states of an implicit contact model: mirroring across the sagittal plane (z -> -z) flips the
            # lateral force, the lateral centre-of-pressure offset (cop states) and the moment components in that plane
            sign[i] = -1.0
    return sign


def mirror_pose_error(model, negate=None, n_samples=20, seed=0, lateral_axis=2):
    """
    Largest distance between a body and its partner's mirror image, over random poses.

    A pose ``q`` is mirrored into ``q' = sign * q[permutation]``; the mirror is right when
    every body's origin at ``q'`` is the reflection (``lateral_axis`` negated) of its
    partner's origin at ``q``. Assumes y up, x forward, and that the left/right bodies
    carry ``_l`` / ``_r`` suffixes.

    Parameters
    ----------
    model : BiosymModel
    negate : iterable of str, optional
        Coordinates that flip sign, see :func:`get_symmetry_signs`.
    n_samples : int
        Number of random poses.
    seed : int
    lateral_axis : int
        Index of the left/right axis of the ground frame.

    Returns
    -------
    float
        Maximum position error in metres.
    """
    names = [c.removeprefix("q_") for c in model.coordinates.names]
    perm = []
    for n in names:
        partner = _mirror_name(n)
        perm.append(names.index(partner) if partner in names else names.index(n))
    nq = len(names)
    sign = get_symmetry_signs(model, negate)[:nq]
    rng = np.random.default_rng(seed)
    q = rng.uniform(-0.5, 0.5, (n_samples, nq))
    for i, n in enumerate(names):
        if n.endswith(("_tx", "_ty", "_tz")):
            q[:, i] = rng.uniform(-0.1, 0.1, n_samples)
        elif n.startswith("knee_angle"):
            q[:, i] = -rng.uniform(0.0, 1.2, n_samples)
    body_names = list(model.fk_body_names)
    partner_of = [body_names.index(_mirror_name(b)) if _mirror_name(b) in body_names else i for i, b in enumerate(body_names)]
    reflect = np.ones(3)
    reflect[lateral_axis] = -1.0

    def origins(qq):
        flat = np.asarray(model.run["FK"](model.default_states.replace(q=jnp.asarray(qq)), model.default_constants))
        return flat.reshape(-1, 3)

    worst = 0.0
    for k in range(n_samples):
        p = origins(q[k])
        pm = origins(sign * q[k][perm])
        worst = max(worst, float(np.abs(pm - p[partner_of] * reflect).max()))
    return worst
