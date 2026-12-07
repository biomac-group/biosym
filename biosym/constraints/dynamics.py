import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.constraints.base_constraint import BaseConstraint


# any constraint needs to be named Constraint, otherwise it will not be found by the OCP class
class Constraint(BaseConstraint):
    """
    Equations of motion at every node: the joint torques needed for the accelerations (RNEA) equal the actuator
    torques plus the contact forces. The acceleration is the backward difference of the joint velocities.

    With a ``periodicity`` constraint, node 0 uses the (mirrored) last node as its predecessor. The actuator and contact
    constraints of the model are part of this constraint.
    """

    def __init__(self, model, settings, args):
        self.model = model
        self.settings = settings.copy()
        self.settings["nvpn"] = model.opt_states.size()
        self.nvar = settings.get("nvar")
        # See ocp/confun.py's Constraints.__init__ for why this falls back to
        # model.coordinates.n when model.fr (Kane's residual, compile_eom=True
        # only) doesn't exist.
        self.ncons_model = len(self.model.fr) if hasattr(self.model, "fr") else self.model.coordinates.n
        self.nq = self.model.coordinates.n
        self.nvpn_opt = model.opt_states.size()
        self.qd_mirror = _periodic_qd_mirror(model, settings)
        self.qd_sign = _periodic_qd_sign(model, settings)
        # Only meaningful at the periodic wrap node (states_prev = mirrored
        # last node): permutes that node's actuator_model block the same way
        # qd_mirror permutes qd, so Hill2d's fiber-velocity backward
        # difference sees the correctly-mirrored predecessor limb.
        self.actuator_mirror = (
            model.actuator_model._periodic_actuator_mirror(model, settings)
            if self.qd_mirror is not None and hasattr(model.actuator_model, "_periodic_actuator_mirror")
            else None
        )
        bodymass = model.variables[(model.variables['name'].str.startswith('m_')) & (model.variables['type'] == "constant")]['x0'].sum()
        # Normalizer for the (Newton-valued) dynamics residual must be a force, not a mass.
        g_mag = float(np.abs(model.default_constants.g).max())
        if g_mag <= 0:      # zero gravity: the scale only normalises the residual, so use standard gravity
            g_mag = 9.80665
        self.body_weight_n = bodymass * g_mag
        # Rows of an implicit contact model that are built inside this constraint's per-node residual, from RNEA's own
        # kinematics (see _fused_law); the contact model then carries no constraints of its own.
        self.ncons_gc = self._law_rows_per_node()
        self.ncons_node = self.ncons_model + self.ncons_gc
        self.row_scale = np.concatenate([np.full(self.ncons_model, 1.0 / self.body_weight_n), np.ones(self.ncons_gc)])

    def _law_rows_per_node(self):
        """Number of contact-law rows appended to every dynamics node, 0 when the contact model keeps its own.

        Possible for an implicit contact model with the instantaneous contact velocity on the RNEA backend, when
        every node is a dynamics node (a periodic problem, or a single node): the law is then evaluated from the
        kinematics RNEA computes for the dynamics, sharing one pass over the bodies.

        Note
        ----
        The periodicity condition is not physical. With the instantaneous velocity the law at a node depends only on that
        node's ``q`` and ``qd``. The condition stands in for "node 0 has a dynamics call", because the law rows are
        returned by the same call as the dynamics residual, and that residual needs a predecessor node for ``qdd``.
        A non-periodic problem has no such call at node 0, so it keeps the contact model's own constraints.
        Kept as is because it is efficient and correct. A fix would add a law-only evaluation at node 0 (``qdd = 0``,
        torque part discarded) with its rows and Jacobian block, and drop the periodicity condition.
        """
        gc = getattr(self.model, "gc_model", None)
        fused = (
            gc is not None
            and getattr(gc, "implicit", False)
            and getattr(gc, "velocity", None) == "instantaneous"
            and hasattr(gc, "law_rows")
            and "rnea_law" in getattr(self.model, "run", {})
            and not getattr(self.model, "compile_eom", True)
            and getattr(self.model, "fused_contact", True)
            and (self.settings.get("nnodes") == 1 or self.qd_mirror is not None)
        )
        if gc is not None and hasattr(gc, "fused_law"):
            gc.fused_law = bool(fused)
        return int(gc.get_n_states()) if fused else 0

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Base dynamics constraint class for biosym constraints.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "nnz": self.get_nnz(),
            "nnz_model": self.ncons_node * self.settings.get("nvpn") * self.settings.get("nnodes"),
            "ncons": self.get_n_constraints(),
            "ncons_pernode": self.ncons_node,
            "row_scale": self.row_scale,
            "n_dyn_nodes": self._n_dyn_nodes(),
            "body_weight_n": self.body_weight_n,
            "nq": self.nq,
        }

    def get_confun(self):
        modelfn_bwd = partial(conf_bwd, self.model)
        modelfn_zero = partial(conf_zero, self.model)
        modelfn_periodic = (
            partial(conf_bwd, self.model, qd_prev_mirror=self.qd_mirror, actuator_prev_mirror=self.actuator_mirror, qd_prev_sign=self.qd_sign)
            if self.qd_mirror is not None else None
        )
        return jax.jit(partial(
            confun, modelfn_bwd, modelfn_zero, modelfn_periodic,
            settings=self.settings, info=self._get_info(), model=self.model,
        ))

    def get_jacobian(self):
        # argnums includes 2 (h): qdd = (qd - qd_prev)/h depends on h, and h in
        # turn depends on the global `dur` (or, if adaptive, on its own h[i]
        # decision variable) -- unlike the pre-refactor system, where qdd was a
        # free variable with zero dependence on dur, this dependency is now real
        # and must be included or IPOPT gets a wrong/missing "dur" gradient.
        modelfn_bwd = jax.jacobian(partial(conf_bwd, self.model), argnums=(0, 1, 2))
        modelfn_zero = jax.jacobian(partial(conf_zero, self.model))
        modelfn_periodic = (
            jax.jacobian(
                partial(conf_bwd, self.model, qd_prev_mirror=self.qd_mirror, actuator_prev_mirror=self.actuator_mirror, qd_prev_sign=self.qd_sign),
                argnums=(0, 1, 2),
            )
            if self.qd_mirror is not None else None
        )
        return jax.jit(partial(
            jacobian, modelfn_bwd, modelfn_zero, modelfn_periodic,
            settings=self.settings, info=self._get_info(), model=self.model,
        ))

    def _n_dyn_nodes(self):
        # Node 0 has no predecessor to finite-difference qdd against -- *unless*
        # the problem is periodic, in which case node 0's natural predecessor is
        # the mirrored last node of the cycle (see _periodic_qd_mirror): that's
        # exactly what the pre-refactor system enforced implicitly, by tying the
        # extra periodic node's qdd (via discretization) to the mirror of qdd_0
        # (via periodicity). With a periodicity constraint, every node 0..nnodes-1
        # is therefore constrained. Without one, node 0's dynamics equation only
        # ever *defined* its own (free) qdd -- it constrained nothing else -- so
        # it's dropped (nodes 1..nnodes-1 remain fully constrained via their
        # predecessor). For nnodes == 1 there is no predecessor at all: qdd is
        # pinned to zero (equilibrium), which *is* a real constraint.
        nnodes = self.settings.get("nnodes")
        if nnodes == 1:
            return 1
        return nnodes if self.qd_mirror is not None else nnodes - 1

    def get_n_constraints(self):
        return self.ncons_node * self._n_dyn_nodes() + self.model.actuator_model.get_n_constraints(self.model, self.settings) + self.model.gc_model.get_n_constraints(self.model, self.settings)

    def get_nnz(self):
        nnz = 0
        if self.model.actuator_model.get_n_constraints(self.model, self.settings) > 0:
            nnz += (self.model.actuator_model.get_nnz(self.model, self.settings))
        if self.model.gc_model.get_n_constraints(self.model, self.settings) > 0:
            nnz += (self.model.gc_model.get_nnz(self.model, self.settings))
        nnodes = self.settings.get("nnodes")
        if nnodes > 1:
            # Each remaining node's finite-difference qdd also depends on its
            # predecessor's qd (one extra qd-sized block per node) and on the
            # step size h, i.e. on the global dur (or, if adaptive, on its own
            # h[i]): one extra scalar column per node.
            nnz += self.ncons_node * (self.nvpn_opt + self.nq + 1) * self._n_dyn_nodes()
        else:
            nnz += self.ncons_node * self.nvpn_opt
        return nnz


def _materialize(states, model):
    """
    Fill placeholder zeros for any missing derived fields (qdd, tau, ext_forces,
    ext_torques). Some model.run[...] functions (e.g. contact model forward
    passes) unpack `states.filter('model').flatten()` positionally against a
    fixed symbol list, so they need all 6 fields present as real arrays even
    though the values of these particular ones are functionally unused there.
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


def calc_actuator_forces(states, model, constants=None, states_prev=None, h=None):
    """The actuator half of calc_forces: internal joint torques only.

    Split out for the fused-contact path, where the ground-contact forward pass
    happens inside the RNEA recursion and so must NOT also be run here. See
    _conf_core.
    """
    if constants is None:
        constants = model.default_constants
    states = _materialize(states, model)
    internal_forces = model.run["actuator_model"](states, constants, states_prev=states_prev, h=h)
    return states.replace(tau=internal_forces.flatten())


def calc_forces(states, model, constants=None, states_prev=None, h=None):
    """
    First stage of the dynamics evaluation: run the ground-contact and actuator
    models' forward passes and inject the resulting forces/torques into states.

    states_prev/h are the previous node's states and the step size to it, used
    only by the actuator model (e.g. Hill2d derives fiber velocity from the
    backward difference of fiber length across the two nodes). Ground contact
    has no such history dependence. None when there is no meaningful
    predecessor (node 0 of a non-periodic problem, a single-node equilibrium
    problem, or a caller outside the dynamics constraint, e.g. GRF tracking) --
    actuators that need it fall back to their own boundary convention (Hill2d:
    zero fiber velocity).
    """
    if constants is None:
        constants = model.default_constants
    states = _materialize(states, model)
    external_forces, external_torques = model.run["gc_model"](states, constants)
    internal_forces = model.run["actuator_model"](states, constants, states_prev=states_prev, h=h)
    return states.replace(
        tau=internal_forces.flatten(),
        ext_forces=external_forces.flatten(),
        ext_torques=external_torques.flatten(),
    )


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def confun_mm_tau(states, constants, model):
    mm = model.run['mass_matrix'](states, constants)
    forcing = model.run['forcing'](states, constants)
    qdd = states.qdd

    # R = M(q)*qdd - forcing
    inertial_force = jnp.matmul(mm, qdd[..., None])[..., 0]
    residuals = inertial_force - forcing
    return residuals


@confun_mm_tau.defjvp
def jvpfun(model, primals, tangents):
    states, constants = primals
    dstates, dconstants = tangents

    mm = model.run['mass_matrix'](states, constants)
    forcing = model.run['forcing'](states, constants)
    qdd = states.qdd
    dqdd = dstates.qdd

    inertial_force = jnp.matmul(mm, qdd[..., None])[..., 0]
    residuals = inertial_force - forcing

    # Compute d(M(q)*qdd) and dforcing using JVP of vector-valued functions.
    # This avoids computing the tangent of the full mass matrix (O(n^2))
    # and instead computes the tangent of the contracted vector (O(n)).
    def mm_qdd_and_forcing(s, c):
        M = model.run['mass_matrix'](s, c)
        F = model.run['forcing'](s, c)
        M_qdd = jnp.matmul(M, qdd[..., None])[..., 0]
        return M_qdd, F

    _, (dmm_qdd, dforcing) = jax.jvp(
        lambda s, c: mm_qdd_and_forcing(s, c),
        (states, constants),
        (dstates, dconstants)
    )

    mm_dqdd = jnp.matmul(mm, dqdd[..., None])[..., 0]
    dresiduals = dmm_qdd + mm_dqdd - dforcing

    return residuals, dresiduals


def confun_rnea_tau(states, constants, model):
    """Direct RNEA dynamics residual: tau_req(q,qd,qdd) - tau_applied.

    RNEA already fuses M(q) qdd + C(q,qd) + g(q) into a single O(n) pass
    without ever forming M or the bias term separately (see
    aba.get_rnea_jax_model's docstring) -- unlike confun_mm_tau, there's no
    intermediate O(n^2) mass-matrix computation to avoid re-differentiating
    (that's what confun_mm_tau's custom_jvp exists for), so this needs no
    custom_jvp of its own: plain reverse-mode autodiff (jax.jacobian, already
    what get_jacobian() below uses for both paths) is already close to a
    hand-derived rule for RNEA, per the RNEA-jacobian investigation in
    performance_bottlenecks.md. Used automatically whenever compile_eom=False
    (measured ~2x faster per call, and cheaper to differentiate, than
    reconstructing mass_matrix/forcing from RNEA and going through
    confun_mm_tau -- reconstruction needs n+2 RNEA evaluations where this
    needs 1 -- see scratch/benchmark_rnea_vs_rnea_massmatrix.py).
    """
    full_tau = jnp.zeros(model.accs.n, dtype=states.qd.dtype).at[model.tau.combined_idx].set(states.tau)
    return model.run["rnea"](states, constants) - full_tau


def _use_fused_contact(model):
    """Whether the dynamics residual should let RNEA compute ground contact.

    Requires the RNEA backend (the SymPy mass_matrix/forcing path has no
    recursion to fuse into), a contact model, and that nothing has switched it
    off -- `settings: {fused_contact: false}` on the collocation config, which
    exists so the two paths can be A/B'd against each other. That comparison is
    not hypothetical: it is what caught a body-ordering mismatch between
    model.rigid_bodies and RNEA's body_specs during development.
    """
    return (
        not getattr(model, "compile_eom", True)
        and "rnea_contact" in getattr(model, "run", {})
        and getattr(model, "fused_contact", True)
    )


def _fused_law(model):
    """Whether the contact-law rows of an implicit contact model are part of the dynamics residual."""
    gc = getattr(model, "gc_model", None)
    return bool(getattr(gc, "fused_law", False)) and "rnea_law" in getattr(model, "run", {})


def _conf_core(model, states, constants, states_prev=None, h=None):
    if _fused_law(model):
        # Torques and contact-law rows from one RNEA sweep: the law is evaluated from the recursion's own kinematics
        # (positions, velocities and rotations of the bodies), so its derivatives come with the dynamics Jacobian and
        # no second kinematics pass is compiled. Returns (residual, law rows).
        states_filled = calc_forces(states, model, constants, states_prev=states_prev, h=h)
        full_tau = jnp.zeros(model.accs.n, dtype=states.qd.dtype).at[model.tau.combined_idx].set(states_filled.tau)
        tau, law = model.run["rnea_law"](states_filled, constants)
        return tau - full_tau, law

    if _use_fused_contact(model):
        # Contact is computed inside the recursion from its own forward
        # kinematics, so only the actuators are evaluated here -- running
        # calc_forces would compute the contact forces a second time,
        # symbolically, which is the expensive thing being avoided.
        states_filled = calc_actuator_forces(
            states, model, constants, states_prev=states_prev, h=h)
        full_tau = jnp.zeros(model.accs.n, dtype=states.qd.dtype).at[
            model.tau.combined_idx].set(states_filled.tau)
        return model.run["rnea_contact"](states_filled, constants) - full_tau

    states_filled = calc_forces(states, model, constants, states_prev=states_prev, h=h)
    if getattr(model, "compile_eom", True):
        return confun_mm_tau(states_filled, constants, model)
    return confun_rnea_tau(states_filled, constants, model)


def _periodic_qd_mirror(model, settings):
    """
    If a periodicity constraint is configured, return the qd permutation that
    maps the end of the gait cycle onto node 0 (used to close the loop for
    node 0's finite-difference qdd, since node 0 otherwise has no predecessor).
    Returns None if there's no periodicity constraint at all.
    """
    for c in settings.get("constraints", []) or []:
        if c.get("name") == "periodicity":
            args = c.get("args") or {}
            nq = model.coordinates.n
            if args.get("symmetry", False):
                from biosym.constraints.periodicity import get_symmetry_indices
                id_symmetry = get_symmetry_indices(model)
                return jnp.array([id_symmetry[nq + i] - nq for i in range(nq)])
            return jnp.arange(nq)
    return None


def _periodic_qd_sign(model, settings):
    """Sign of each qd entry under the periodic mirror (see periodicity.get_symmetry_signs), or None."""
    for c in settings.get("constraints", []) or []:
        if c.get("name") == "periodicity":
            args = c.get("args") or {}
            if args.get("symmetry", False) and args.get("mirror_negate"):
                from biosym.constraints.periodicity import get_symmetry_signs

                nq = model.coordinates.n
                return jnp.array(get_symmetry_signs(model, args["mirror_negate"])[nq : 2 * nq])
    return None


def conf_bwd(model, states, states_prev, h, constants, qd_prev_mirror=None, actuator_prev_mirror=None, qd_prev_sign=None):
    """
    qdd is derived from a backward-Euler finite difference of qd,
    qdd = (qd - qd_prev) / h. If qd_prev_mirror is given (periodic wrap at
    node 0, tying it to the mirrored last node of the cycle), it's applied
    to states_prev.qd before differencing.

    The residual is returned multiplied by h: M(q)*qdd - forcing, scaled by
    h, is M(q)*(qd - qd_prev) - h*forcing -- the same zero set (h > 0 always),
    but without the 1/h and 1/h^2 terms that a bare "divide by h" formulation
    puts into the Jacobian's qd/qd_prev and h/dur columns. Those blow up as h
    shrinks (e.g. once dur drifts toward its lower bound with many nodes),
    degrading the constraint's conditioning; this form stays well-scaled.
    Autodiff resolves the multiply-by-h/divide-by-h cancellation exactly, so
    this is not merely an algebraic simplification done by hand -- it changes
    what's actually returned (and hence exposed to the NLP solver).

    states_prev/h are also handed to the actuator model (see calc_forces), so
    Hill2d can derive its own fiber velocity the same way. actuator_prev_mirror
    is actuator_prev_mirror's qd_prev_mirror counterpart: at the periodic wrap
    node, states_prev is the mirrored last node's states, so its
    actuator_model block needs the same L/R permutation before Hill2d diffs
    against it, otherwise a symmetric gait's fiber-velocity signs come out
    swapped between limbs.
    """
    qd_prev = states_prev.qd if qd_prev_mirror is None else states_prev.qd[qd_prev_mirror]
    if qd_prev_sign is not None:
        qd_prev = qd_prev * qd_prev_sign
    states = states.replace(qdd=(states.qd - qd_prev) / h)
    actuator_states_prev = (
        states_prev
        if actuator_prev_mirror is None
        else states_prev.replace(actuator_model=states_prev.actuator_model[actuator_prev_mirror])
    )
    core = _conf_core(model, states, constants, states_prev=actuator_states_prev, h=h)
    if isinstance(core, tuple):                       # dynamics residual (scaled by h) and the contact-law rows
        return jnp.concatenate([h * core[0], core[1]])
    return h * core


def conf_zero(model, states, constants):
    """Single-node problems: no neighbor exists at all, so qdd == 0. Likewise
    no predecessor states for the actuator model (Hill2d falls back to its own
    zero-fiber-velocity boundary convention)."""
    states = states.replace(qdd=jnp.zeros_like(states.qd))
    core = _conf_core(model, states, constants)
    return jnp.concatenate(core) if isinstance(core, tuple) else core


def _node_h(globals_dict, settings, n_intervals):
    if settings.get("discretization", {}).get("args", {}).get("adaptive_h", False):
        return globals_dict.h[:n_intervals]
    nnodes_dur = settings.get("nnodes_dur")
    return jnp.ones(n_intervals) * globals_dict.dur / (nnodes_dur - 1)


def compute_qdd_fd(states_list, globals_dict, settings):
    """
    Backward-Euler finite-difference qdd from qd, for every node in states_list.
    Node 0 reuses the node-0/1 interval's value, since there is no earlier
    neighbor to difference against.
    """
    n_total = len(states_list)
    if n_total == 1:
        return jnp.zeros_like(states_list.qd)
    h = _node_h(globals_dict, settings, n_total - 1)
    qdd_bwd = (states_list.qd[1:] - states_list.qd[:-1]) / h[:, None]
    return jnp.concatenate([qdd_bwd[0:1], qdd_bwd], axis=0)


def confun(modelfn_bwd, modelfn_zero, modelfn_periodic, states_list, globals_dict, settings, info, model):
    nnodes = settings.get("nnodes")
    constants = model.default_constants

    if nnodes == 1:
        vals = modelfn_zero(states_list[0], constants)[None, ...]
    elif modelfn_periodic is not None:
        # h[k] is the step from node k to node k+1; h[-1] is the wrap step
        # (last real node -> the extra periodic node / mirrored node 0).
        h = _node_h(globals_dict, settings, nnodes)
        val0 = modelfn_periodic(states_list[0], states_list[nnodes - 1], h[-1], constants)[None, ...]
        vals_rest = jax.vmap(modelfn_bwd, in_axes=(0, 0, 0, None))(
            states_list[1:nnodes], states_list[0 : nnodes - 1], h[: nnodes - 1], constants
        )
        vals = jnp.concatenate([val0, vals_rest], axis=0)
    else:
        h = _node_h(globals_dict, settings, nnodes - 1)
        vals = jax.vmap(modelfn_bwd, in_axes=(0, 0, 0, None))(
            states_list[1:nnodes], states_list[0 : nnodes - 1], h, constants
        )
    data_model = (jnp.asarray(info['row_scale']) * vals).reshape(-1)  # dynamics rows in body weights, law rows as they are

    if model.actuator_model.get_n_constraints(model, settings) > 0:
        c_act = model.actuator_model.constraints((states_list, globals_dict), constants, model, settings)
        data_out = jnp.concatenate([data_model, c_act.flatten().squeeze()])
    else:
        data_out = data_model

    if model.gc_model.get_n_constraints(model, settings) > 0:
        c_gc = model.gc_model.constraints((states_list, globals_dict), constants, model, settings)
        data_out = jnp.concatenate([data_out, c_gc.flatten().squeeze()])
    return data_out


def _flatten_model_jac(jac):
    return jnp.concatenate((jac.q, jac.qd, jac.gc_model, jac.actuator_model), axis=-1)


def _h_column(nnodes, nnodes_dur, nvpn, adaptive_h, interval_idx):
    """
    Column index (and d(h)/d(decision variable) scale factor) for the global
    variable that a given interval's step size h derives from: dur itself when
    h is a fixed fraction of it, or that interval's own h[i] decision variable
    when adaptive. Mirrors discretization.py's duration/h column convention.
    """
    if adaptive_h:
        return nnodes * nvpn + interval_idx, 1.0
    return nnodes_dur * nvpn, 1.0 / (nnodes_dur - 1)


def jacobian(modelfn_bwd, modelfn_zero, modelfn_periodic, states_list, globals_dict, settings, info, model):
    nvpn = states_list[0].size()
    nq = info["nq"]
    nnodes = settings.get("nnodes")
    nnodes_dur = settings.get("nnodes_dur")
    ncons_sympy = info["ncons_pernode"]
    constants = model.default_constants
    adaptive_h = settings.get("discretization", {}).get("args", {}).get("adaptive_h", False)

    # Sparsity structure (rows/cols) below is built with plain NumPy instead of
    # jnp, and outside of vmap/lax control flow. It depends only on Python ints
    # (nnodes, nvpn, nq, ncons_sympy, ...) known at trace time, never on traced
    # values, so tracing it with jnp only bloats the HLO graph XLA has to
    # optimize (arange/tile/repeat/concatenate per node) without changing the
    # result -- costly at high nnodes since it scales with node count. Building
    # it eagerly in Python/NumPy keeps only the real per-node AD values (data)
    # flowing through jax/vmap; the indices are embedded as constants.
    if nnodes == 1:
        jac_0 = modelfn_zero(states_list[0], constants)
        row_block0 = np.arange(ncons_sympy)
        col_block0 = np.arange(nvpn)
        rows_out = np.repeat(row_block0, nvpn)
        cols_out = np.tile(col_block0, ncons_sympy)
        data_out = _flatten_model_jac(jac_0).flatten()
    else:
        periodic = modelfn_periodic is not None
        h = _node_h(globals_dict, settings, nnodes if periodic else nnodes - 1)

        # Nodes 1..nnodes-1: dense current-node block + a "previous node" qd
        # neighbor block + a scalar h/dur column. If not periodic, node 0 is
        # not constrained here (see _n_dyn_nodes) and rows start at node 1's
        # block instead of node 0's.
        jac_curr, jac_prev, jac_h = jax.vmap(modelfn_bwd, in_axes=(0, 0, 0, None))(
            states_list[1:nnodes], states_list[0 : nnodes - 1], h[: nnodes - 1] if periodic else h, constants
        )

        row_offset = 0 if periodic else -1

        def _node_block_indices(n):
            row_block = (n + row_offset) * ncons_sympy + np.arange(ncons_sympy)
            col_block = nvpn * n + np.arange(nvpn)
            rows_curr = np.repeat(row_block, nvpn)
            cols_curr = np.tile(col_block, ncons_sympy)

            # qd sits right after q in the node's flattened state vector.
            col_block_prev = (n - 1) * nvpn + nq + np.arange(nq)
            rows_prev = np.repeat(row_block, nq)
            cols_prev = np.tile(col_block_prev, ncons_sympy)

            # This node's own dynamics equation uses h[n - 1] (interval n-1 -> n).
            h_col, h_scale = _h_column(nnodes, nnodes_dur, nvpn, adaptive_h, n - 1)
            rows_h = row_block
            cols_h = np.full((ncons_sympy,), h_col, dtype=int)

            rows = np.concatenate((rows_curr, rows_prev, rows_h))
            cols = np.concatenate((cols_curr, cols_prev, cols_h))
            return rows, cols, h_scale

        _indices_and_scale = [_node_block_indices(n) for n in range(1, nnodes)]
        rows_rest = np.concatenate([r for r, _, _ in _indices_and_scale])
        cols_rest = np.concatenate([c for _, c, _ in _indices_and_scale])
        h_scale_rest = jnp.asarray([s for _, _, s in _indices_and_scale])

        def _node_block_data(jac_c, jac_p, jac_h_n, h_scale_n):
            data_curr = _flatten_model_jac(jac_c).flatten()
            data_prev = jac_p.qd.flatten()
            data_h = jac_h_n * h_scale_n
            return jnp.concatenate((data_curr, data_prev, data_h))

        data_rest = jax.vmap(_node_block_data)(jac_curr, jac_prev, jac_h, h_scale_rest)
        data_rest = data_rest.reshape(-1)

        if periodic:
            # Node 0: dense current-node block + a mirrored "wrap" qd neighbor
            # block + the wrap interval's h/dur column, pointing at the last
            # real dynamics node (nnodes - 1) / interval (nnodes - 1).
            jac_curr0, jac_wrap0, jac_h0 = modelfn_periodic(states_list[0], states_list[nnodes - 1], h[-1], constants)
            row_block0 = np.arange(ncons_sympy)
            col_block0 = np.arange(nvpn)
            rows_curr0 = np.repeat(row_block0, nvpn)
            cols_curr0 = np.tile(col_block0, ncons_sympy)
            data_curr0 = _flatten_model_jac(jac_curr0).flatten()

            col_block_wrap0 = (nnodes - 1) * nvpn + nq + np.arange(nq)
            rows_wrap0 = np.repeat(row_block0, nq)
            cols_wrap0 = np.tile(col_block_wrap0, ncons_sympy)
            data_wrap0 = jac_wrap0.qd.flatten()

            h_col0, h_scale0 = _h_column(nnodes, nnodes_dur, nvpn, adaptive_h, nnodes - 1)
            rows_h0 = row_block0
            cols_h0 = np.full((ncons_sympy,), h_col0, dtype=int)
            data_h0 = jac_h0 * h_scale0

            rows_out = np.concatenate((rows_curr0, rows_wrap0, rows_h0, rows_rest))
            cols_out = np.concatenate((cols_curr0, cols_wrap0, cols_h0, cols_rest))
            data_out = jnp.concatenate((data_curr0, data_wrap0, data_h0, data_rest))
        else:
            rows_out, cols_out, data_out = rows_rest, cols_rest, data_rest

    data_out = (jnp.asarray(info['row_scale'])[np.asarray(rows_out) % ncons_sympy] * data_out).reshape(-1)

    row_offset = info.get('ncons_pernode') * info.get('n_dyn_nodes')
    if model.actuator_model.get_n_constraints(model, settings) > 0:
        rows_act_con, cols_act_con, data_act_con = model.actuator_model.jacobian(
            (states_list, globals_dict), constants, model, settings
        )
        rows_act_con = rows_act_con + row_offset  # Shift row indices to avoid overlap
        rows_out = jnp.concatenate([rows_out, rows_act_con], axis=0)
        cols_out = jnp.concatenate([cols_out, cols_act_con], axis=0)
        data_out = jnp.concatenate([data_out, data_act_con], axis=0)
        row_offset = row_offset + model.actuator_model.get_n_constraints(model, settings)

    if model.gc_model.get_n_constraints(model, settings) > 0:
        rows_gc_con, cols_gc_con, data_gc_con = model.gc_model.jacobian(
            (states_list, globals_dict), constants, model, settings
        )
        rows_gc_con = rows_gc_con + row_offset  # Shift row indices past the model + actuator blocks
        rows_out = jnp.concatenate([rows_out, rows_gc_con], axis=0)
        cols_out = jnp.concatenate([cols_out, cols_gc_con], axis=0)
        data_out = jnp.concatenate([data_out, data_gc_con], axis=0)
    return rows_out, cols_out, data_out
