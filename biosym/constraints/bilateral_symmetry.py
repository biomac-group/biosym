import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.constraints.base_constraint import BaseConstraint
from biosym.constraints.periodicity import get_symmetry_indices


class Constraint(BaseConstraint):
    """
    Constraint requiring the left and right sides to match, within a node.

    HOW THIS DIFFERS FROM periodicity
    ---------------------------------
    periodicity relates node 0 to node N, optionally through the left-right
    mirror, and is a statement about the ends of a trajectory. This relates a
    node to ITSELF through the mirror, and is a statement about a pose. The two
    coincide only when there is a single node, which is why the standing
    problem could borrow periodicity for the job -- by accident, not by design.

    Keeping them apart also avoids a defect that appears when periodicity is
    used this way. Its Jacobian writes a +1 and a -1 for each row, at columns
    `dim` and `id_symmetry[dim]`. For a coordinate the mirror maps to itself
    (the pelvis, lumbar, tail and neck of a sagittal model) those are the same
    column when nnodes_dur is 1, so the entries cancel and the row is
    structurally zero. Roughly a third of the rows in a standing problem are
    then empty, which violates the constraint qualification IPOPT relies on and
    shows up as slow dual convergence. This file emits one row per mirrored
    PAIR and no rows at all for self-mapped coordinates, so the defect cannot
    arise.

    WARNING: WHAT THIS DOES TO A GAIT
    ---------------------------------
    Applied at every node of a multi-node problem, this forces the left side to
    equal the right side at every instant. That is a pronk -- both sides in
    phase, hopping. It is very probably not what you want, and it is not what
    periodicity's `symmetry: true` does. There is no default for `nodes` when
    nnodes > 1 for exactly this reason: the choice has to be deliberate.

    Legitimate multi-node uses are things like pinning a single node's pose
    (nodes: [0]) as a boundary condition. Enforcing a symmetric GAIT is
    periodicity's job, not this one's.

    Parameters
    ----------
    fields : list of str, optional
        Which state blocks to mirror, from "q", "qd", "gc_model",
        "actuator_model". Default ["q"], matching the standing setup that
        excluded qd and actuator_model from periodicity's mirror.
    nodes : {"all", "first"} or list of int, optional
        Which nodes to apply the mirror at. Required when nnodes > 1; see the
        warning above. Defaults to "all" for a single-node problem, where the
        two are the same thing.
    exclude : list of str, optional
        Coordinate names to leave unmirrored, with or without the "q_" prefix.
        Naming either side of a pair drops that pair.
    """

    def __init__(self, model, settings, args):
        self.model = model
        self.settings = settings.copy()
        self.args = args or {}

        self.nvpn = model.opt_states.size()
        self.nnodes = int(settings.get("nnodes", 1))
        self.nnodes_dur = int(settings.get("nnodes_dur", self.nnodes))

        # Flat per-node layout and the mirror map, taken from periodicity so
        # the two can never disagree about which coordinate pairs with which.
        names = list(model.coordinates.names) + list(model.speeds.names)
        if model.contact_model.get_n_states() > 0:
            names += list(model.contact_model.state_vector)
        if model.actuator_model.get_n_states() > 0:
            names += list(model.actuator_model.state_vector)
        self.flat_names = names
        mirror = get_symmetry_indices(model)

        sizes = [
            ("q", model.coordinates.n),
            ("qd", model.speeds.n),
            ("gc_model", model.contact_model.get_n_states()),
            ("actuator_model", model.actuator_model.get_n_states()),
        ]
        known = [n for n, _ in sizes]
        fields = list(self.args.get("fields", ["q"]))
        unknown = [f for f in fields if f not in known]
        if unknown:
            raise ValueError(
                f"bilateral_symmetry: unknown fields {unknown}. Valid: {known}")

        allowed, start = set(), 0
        for name, size in sizes:
            if name in fields:
                allowed.update(range(start, start + size))
            start += size

        exclude = {c if c.startswith("q_") else f"q_{c}"
                   for c in self.args.get("exclude", [])}

        # One row per mirrored pair, keyed on the lower index so each pair is
        # counted once. Self-mapped coordinates are skipped: mirroring them
        # asks q == q, which is a zero row carrying no information.
        pairs = []
        for i in range(self.nvpn):
            j = int(mirror[i])
            if j <= i or i not in allowed or j not in allowed:
                continue
            if names[i] in exclude or names[j] in exclude:
                continue
            pairs.append((i, j))
        if not pairs:
            raise ValueError(
                "bilateral_symmetry: no mirrored pairs found in fields "
                f"{fields}. Check that coordinate names use the '_r' / '_l' "
                f"convention. Available: {names}")
        self.pairs = pairs
        self.left = jnp.array([i for i, _ in pairs], dtype=int)
        self.right = jnp.array([j for _, j in pairs], dtype=int)

        nodes = self.args.get("nodes")
        if nodes is None:
            if self.nnodes > 1:
                raise ValueError(
                    "bilateral_symmetry: 'nodes' must be set explicitly when "
                    "nnodes > 1. Applying the mirror at every node forces the "
                    "left and right sides to move in phase, which is a pronk, "
                    "not a symmetric walk. Use nodes: [0] for a boundary "
                    "condition, or periodicity with symmetry: true for a "
                    "symmetric gait. Pass nodes: 'all' if you really want the "
                    "in-phase constraint.")
            nodes = "all"
        if nodes == "all":
            self.nodes = list(range(self.nnodes))
        elif nodes == "first":
            self.nodes = [0]
        else:
            self.nodes = [int(n) for n in nodes]
        bad = [n for n in self.nodes if not 0 <= n < self.nnodes_dur]
        if bad:
            raise ValueError(
                f"bilateral_symmetry: node indices {bad} outside "
                f"[0, {self.nnodes_dur - 1}].")

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Requires left and right sides to match within a node.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "left": self.left,
            "right": self.right,
            "nodes": self.nodes,
            "n_pairs": len(self.pairs),
            "pair_names": [(self.flat_names[i], self.flat_names[j])
                           for i, j in self.pairs],
            "nvpn": self.nvpn,
            "ncons": self.get_n_constraints(),
            "nnz": self.get_nnz(),
        }

    def get_confun(self):
        """:return: The constraint function."""
        return jax.jit(partial(confun, info=self._get_info()))

    def get_jacobian(self):
        """:return: The Jacobian of the constraint function."""
        return jax.jit(partial(jacobian, info=self._get_info()))

    def get_n_constraints(self):
        """One row per mirrored pair per requested node."""
        return len(self.pairs) * len(self.nodes)

    def get_nnz(self):
        """Two entries per row: the left member and the right member. The
        pair members are always distinct columns, so unlike periodicity's
        self-mapped rows nothing cancels here."""
        return 2 * self.get_n_constraints()


def confun(states_list, globals_dict, info):
    """
    Evaluate the constraint function.

    :param states_list: States for every node.
    :param globals_dict: Global variables (unused: the mirror is a function of
        pose alone, with no dur or speed dependence).
    :param info: Information about the constraint.
    :return: left minus right for every pair at every requested node, zero when
        the pose is bilaterally symmetric.
    """
    rows = []
    for n in info["nodes"]:
        flat = states_list[n].flatten()
        rows.append(flat[info["left"]] - flat[info["right"]])
    return jnp.concatenate(rows)


def jacobian(states_list, globals_dict, info):
    """
    Sparse (rows, cols, data) Jacobian of the constraint function.

    Written by hand rather than by autodiff: the residual is a difference of
    two decision variables, so the derivative is exactly +1 and -1 and there
    is nothing for autodiff to discover.

    Column convention matches the rest of the toolbox: per-node state blocks
    laid out q, qd, gc_model, actuator_model, node index varying slowest, so
    column = node * nvpn + index_within_node. No globals column.
    """
    n_pairs = info["n_pairs"]
    nvpn = info["nvpn"]

    r, c, d = [], [], []
    for k, n in enumerate(info["nodes"]):
        rows = jnp.arange(n_pairs, dtype=int) + k * n_pairs
        r.append(rows)
        r.append(rows)
        c.append(info["left"] + n * nvpn)
        c.append(info["right"] + n * nvpn)
        d.append(jnp.ones(n_pairs, dtype=float))
        d.append(-jnp.ones(n_pairs, dtype=float))

    return (jnp.concatenate(r), jnp.concatenate(c), jnp.concatenate(d))