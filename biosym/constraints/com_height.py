import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.constraints.base_constraint import BaseConstraint


class Constraint(BaseConstraint):
    """
    Constraint requiring the body's centre of mass to stay above a height.

    WHAT THIS IS FOR
    ----------------
    Only the contact spheres know the ground exists. Every other body is free
    to pass through y = 0, so a pose folded onto itself with its trunk
    underground satisfies dynamics, periodicity and contact_share exactly. It
    is not a badly ranked solution, it is one the problem currently permits.

    A single height floor removes that whole family without saying anything
    about what a good pose looks like: it draws a line under the solution set
    rather than ranking within it. Stated as an inequality rather than priced,
    for the same reason contact_share is -- a bounded penalty can be bought.

    WHAT IS ACTUALLY MEASURED
    -------------------------
    The mass-weighted mean height of the body ORIGINS, from the model's own
    forward kinematics:

        h = sum_i (m_i * y_i) / sum_i m_i

    This is not exactly the centre of mass. The true CoM adds each body's
    mass-centre offset expressed in ground, which needs body orientations that
    run["FK"] does not return. The difference is bounded by the largest
    body-fixed mass-centre offset (a few mm on this model) and is the same
    sign for every pose, so it shifts the metric by a near-constant amount
    rather than changing which poses pass. Since the threshold is calibrated
    against this metric and not against an anatomical number, that shift is
    absorbed by the calibration. Do not read `h` as a published CoM height.

    Body order is taken to match model.rigid_bodies, which is the ordering
    run["FK"] returns and the ordering HuntCrossley._contrib_fk_idx assumes.

    CHOOSING min_height
    -------------------
    Expressed as a fraction of a reference length so it carries across models
    of any size. Calibrate it: evaluate the metric on solutions you have
    already judged good and bad by eye, and put the threshold in the gap. A
    value that also excludes poses you consider fine is too high -- this
    constraint is meant to remove the physically invalid family, not to
    prescribe a posture.

    Parameters
    ----------
    min_height : float
        Required height as a fraction of L_ref. No default: this number
        decides which solutions exist, so it is stated in the setup file
        rather than inherited silently.
    L_ref : float, optional
        Reference length in metres. Defaults to the model's characteristic
        length, the same quantity HuntCrossley.process_eom uses for its
        smoothing scales.
    axis : int, optional
        Index of the vertical axis in the ground frame. Default 1 (y up).
    """

    def __init__(self, model, settings, args):
        self.model = model
        self.settings = settings.copy()
        self.args = args or {}

        if not hasattr(model, "run") or "FK" not in model.run:
            raise ValueError(
                "com_height needs a model exposing run['FK'].")

        if "min_height" not in self.args:
            raise ValueError(
                "com_height needs 'min_height', as a fraction of L_ref. There "
                "is no safe default: the value decides which poses are "
                "feasible. Calibrate it on solutions you have already judged.")
        self.min_height = float(self.args["min_height"])
        self.axis = int(self.args.get("axis", 1))

        mass = np.asarray(model.default_constants.mass, dtype=float).ravel()
        total = float(mass.sum())
        if total <= 0:
            raise ValueError("com_height: model has no mass.")
        self.weights = jnp.asarray(mass / total)
        self.n_bodies = mass.size

        L_ref = float(self.args.get("L_ref", 0.0))
        if L_ref <= 0:
            L_ref = float(np.max(np.abs(
                np.asarray(model.default_constants.offset).reshape(-1, 3)
            ).sum(axis=1)))
        if L_ref <= 0:
            raise ValueError(
                "com_height: could not derive a reference length; set L_ref.")
        self.L_ref = L_ref

        self.nvpn = model.opt_states.size()

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Requires the centre of mass to stay above a height.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "weights": self.weights,
            "axis": self.axis,
            "min_height": self.min_height,
            "L_ref": self.L_ref,
            "n_bodies": self.n_bodies,
            "ncons": self.get_n_constraints(),
            "nnz": self.get_nnz(),
        }

    def get_confun(self):
        """:return: The constraint function."""
        fun = partial(confun, model=self.model,
                      settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_jacobian(self):
        """:return: The Jacobian of the constraint function."""
        fun = partial(jacobian, model=self.model,
                      settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_n_constraints(self):
        """One row per node: the floor applies at every instant."""
        return self.settings.get("nnodes")

    def get_nnz(self):
        """Declared dense, as contact_share does. The true Jacobian is block
        diagonal (a node's height depends only on that node's q), but hand
        deriving the sparsity saves little here and is easy to get wrong."""
        return self.get_n_constraints() * self.settings.get("nnodes_dur") * self.nvpn

    def get_bounds(self):
        """One-sided: margin >= 0. 2e19 is IPOPT's infinity."""
        n = self.get_n_constraints()
        return np.zeros(n), np.full(n, 2e19)


def _materialise(states, model):
    """Fill the derived fields the optimizer leaves as None.

    run["FK"] expects the full model state vector, but opt_states drops
    qdd/tau/ext_forces/ext_torques since they are not decision variables.
    Body positions depend only on q, so zeros are correct here.
    """
    fills = {}
    if states.qdd is None:
        fills["qdd"] = jnp.zeros(model.accs.n)
    if states.tau is None:
        fills["tau"] = jnp.zeros(model.tau.n)
    if states.ext_forces is None:
        fills["ext_forces"] = jnp.zeros(model.ext_forces.n)
    if states.ext_torques is None:
        fills["ext_torques"] = jnp.zeros(model.ext_torques.n)
    return states.replace(**fills) if fills else states


def com_heights(states_list, model, settings, info):
    """Mass-weighted mean body-origin height per node, in metres. Shape (n,)."""
    s = states_list.states if hasattr(states_list, "states") else states_list
    constants = model.default_constants
    nnodes = settings["nnodes"]

    def node_height(node_states):
        pos = jnp.asarray(
            model.run["FK"](_materialise(node_states, model), constants))
        pos = pos.reshape(-1, 3)
        return jnp.sum(info["weights"] * pos[:, info["axis"]])

    q = jnp.asarray(s.q)
    if q.ndim == 1:
        return node_height(s)[None]
    # vmap rather than a Python loop over nodes: the loop would inline one copy
    # of the FK expression per node into the traced graph, so compile time
    # would grow linearly with nnodes. Same reasoning as node_shares.
    return jax.vmap(node_height)(s[:nnodes])


def _margin(states_list, model, settings, info):
    """(h - h_min) / L_ref: negative when collapsed, zero at the floor.

    Divided by L_ref so the residual is dimensionless and O(1) whatever the
    animal's size, which keeps the row comparable with the other constraints
    under IPOPT's scaling.
    """
    h = com_heights(states_list, model, settings, info)
    return (h - info["min_height"] * info["L_ref"]) / info["L_ref"]


def confun(states_list, globals_dict, model, settings, info):
    """
    Evaluate the constraint function.

    :param states_list: States for every node.
    :param globals_dict: Global variables (unused: height depends on pose alone).
    :param model: biosym model object.
    :param settings: Settings for the constraint.
    :param info: Information about the constraint.
    :return: The margin, non-negative when the requirement is met.
    """
    return _margin(states_list, model, settings, info)


def jacobian(states_list, globals_dict, model, settings, info):
    """
    Sparse (rows, cols, data) Jacobian of the constraint function.

    Column convention matches the rest of the toolbox: per-node state blocks
    laid out q, qd, gc_model, actuator_model, node index varying slowest, so
    column = node * nvpn + index_within_node. No globals column, since the
    residual has no dur/speed dependence.
    """
    jac = jax.jacobian(
        lambda sl: _margin(sl, model, settings, info)
    )(states_list)

    dense = jnp.concatenate(
        (jac.q, jac.qd, jac.gc_model, jac.actuator_model), axis=-1
    )                                        # (ncons, nnodes_dur, nvpn)
    ncons = dense.shape[0]
    dense = dense.reshape(ncons, -1)
    n_cols = dense.shape[1]

    rows = jnp.repeat(jnp.arange(ncons, dtype=int), n_cols)
    cols = jnp.tile(jnp.arange(n_cols, dtype=int), ncons)
    return rows, cols, dense.reshape(-1)