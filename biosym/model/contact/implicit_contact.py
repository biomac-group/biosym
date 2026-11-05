"""
Implicit ground contact: the contact forces are decision variables.

The BioMAC-Sim-Toolbox treats the contact forces as states tied to the contact law by constraints. This wraps any
explicit contact model (``biomacsphere``, ``huntcrossley``, ...) the same way:

* every body that receives contact forces gets six states, ``F_xyz`` [body weights] and ``M_xyz`` [body weights x m],
  the force and the moment about the body origin in the ground frame, as ``BaseContact.forward`` returns them;
* the dynamics (RNEA) read the *states* as the external loads, so the force law is not evaluated inside the
  differentiated dynamics;
* a constraint per node ties the states to the law, ``state - law(q, qd) / body_weight = 0``.

Consequences: contact forces enter the prior (and any other objective) as free variables with a tight constraint instead
of as a stiff function of ``q`` and ``qd``, and a stiff law no longer sits inside the dynamics residual's Jacobian.
Selected with ``implicit="true"`` on the ``<ground_contact_model>`` of a contact XML.
"""

import jax
import jax.numpy as jnp
import numpy as np

_COMPONENTS = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")


class ImplicitContact:
    """Wraps a contact model ``inner`` and exposes its per-body forces and moments as states."""

    implicit = True

    def __init__(self, inner, velocity="instantaneous"):
        if velocity not in ("instantaneous", "backward_difference"):
            raise ValueError(f"velocity must be 'instantaneous' or 'backward_difference', got {velocity!r}")
        self.inner = inner
        self.bodies = list(inner.get_bodies())
        self.velocity = velocity
        self._body_weight = None

    def __getattr__(self, name):
        # everything else (geometries, depth_fn, force_fn, plot, ...) is the wrapped law's
        if name in ("inner", "bodies", "_body_weight") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    # ---- structure
    def get_bodies(self):
        return list(self.bodies)

    def get_n_bodies(self):
        return len(self.bodies)

    def get_n_states(self):
        return 6 * len(self.bodies)

    def get_n_constants(self):
        return self.inner.get_n_constants()

    @property
    def state_vector(self):
        return [f"gc_{b}_{c}" for b in self.bodies for c in _COMPONENTS]

    def get_states(self):
        return self.state_vector

    def get_constants(self):
        return self.inner.get_constants()

    def process_eom(self, model, **kwargs):
        self._body_weight = float(kwargs["body_weight"])
        self.inner.process_eom(model, **kwargs)

    def reset(self):
        self.inner.reset()

    # ---- dynamics side: the states are the loads
    def forward(self, states, constants, model):
        """Forces and moments per body (ground frame, N and N m) read from the contact states."""
        gc = jnp.asarray(states.gc_model)
        block = gc.reshape(gc.shape[:-1] + (len(self.bodies), 6)) * self._body_weight
        return block[..., :3], block[..., 3:]

    # ---- the law, normalised like the states
    def law(self, node, constants, model):
        """Contact law at one node, ``(bodies, 6)`` in body weights."""
        forces, moments = self.inner.forward(node, constants, model)
        return jnp.concatenate([forces, moments], axis=-1) / self._body_weight

    def initial_gc_states(self, states, constants, model):
        """Contact states that satisfy the law at every node of ``states`` (flat ``(nodes, 6 bodies)``)."""
        law = jax.vmap(lambda node: self.law(node, constants, model))(states)
        return law.reshape(law.shape[0], -1)

    # ---- constraints: state = law
    def _residual(self, node, constants, model):
        gc = jnp.asarray(node.gc_model).reshape(len(self.bodies), 6)
        return (gc - self.law(node, constants, model)).reshape(-1)

    def _residual_bd(self, node, q_prev, dur, n_intervals, constants, model):
        """Residual with the contact points' velocity taken as the backward difference of their positions, as the toolbox
        does (the angular velocity of the foot, for the slip at the sphere's contact station, stays instantaneous)."""
        inner = self.inner
        consts = constants.filter("model").to_array()
        pos, _, nrm, body_pos, omega = inner._geometry_kinematics(node.q, node.qd, consts)
        pos_prev = inner._geometry_kinematics(q_prev, jnp.zeros_like(q_prev), consts)[0]
        vel = (pos - pos_prev) / (dur / n_intervals)
        forces, app, _, _ = inner._contributions_from_geometry(pos, vel, nrm, omega)
        moments = jnp.cross(app - body_pos[inner._contrib_fk_idx], forces)
        law = jnp.concatenate([inner._aggregate_to_bodies(forces, inner._contrib_body_slot),
                               inner._aggregate_to_bodies(moments, inner._contrib_body_slot)], axis=-1) / self._body_weight
        return (jnp.asarray(node.gc_model).reshape(len(self.bodies), 6) - law).reshape(-1)

    def _first_node(self):
        # instantaneous: constrained on nodes 0..n-1; backward difference: on nodes 1..n (node 0 is the mirror of node n)
        return 1 if self.velocity == "backward_difference" else 0

    def get_n_constraints(self, model=None, settings=None, *args, **kwargs):
        return 6 * len(self.bodies) * int(settings["nnodes"]) if settings is not None else 0

    def get_nnz(self, model, settings):
        nq, nc = int(model.coordinates.n), 6 * len(self.bodies)
        n = int(settings["nnodes"])
        if self.velocity == "backward_difference":
            return n * nc * (2 * nq + nc + nq + 1)
        return n * nc * (2 * nq + nc)

    def constraints(self, states, constants, model, settings):
        states_list, globals_ = states
        inner_states = states_list.states if hasattr(states_list, "states") else states_list
        n = int(settings["nnodes"])
        if self.velocity == "backward_difference":
            n_int = int(settings.get("nnodes_dur", n + 1)) - 1
            dur = jnp.reshape(jnp.asarray(globals_.dur), ())
            nodes, prev = inner_states[1: n + 1], inner_states.q[0: n]
            return jax.vmap(lambda s, qp: self._residual_bd(s, qp, dur, n_int, constants, model))(nodes, prev).reshape(-1)
        return jax.vmap(lambda s: self._residual(s, constants, model))(inner_states[:n]).reshape(-1)

    def jacobian(self, states, constants, model, settings):
        """Dense per-node blocks over (q, qd, contact states); rows are node-major as ``constraints``."""
        states_list, globals_ = states
        inner_states = states_list.states if hasattr(states_list, "states") else states_list
        n = int(settings["nnodes"])
        nq, nc = int(model.coordinates.n), 6 * len(self.bodies)
        if self.velocity == "backward_difference":
            return self._jacobian_bd(inner_states, globals_, constants, model, settings, n, nq, nc)
        nodes = inner_states[:n]
        jac = jax.vmap(jax.jacobian(lambda s: self._residual(s, constants, model)))(nodes)
        block = jnp.concatenate([jac.q, jac.qd, jac.gc_model], axis=-1)            # (n, nc, 2 nq + nc)
        ncol = 2 * nq + nc
        nvpn = int(model.opt_states.size())
        rows = (np.arange(n)[:, None] * nc + np.repeat(np.arange(nc), ncol)[None, :]).reshape(-1)
        cols = (np.arange(n)[:, None] * nvpn + np.tile(np.arange(ncol), nc)[None, :]).reshape(-1)
        return jnp.asarray(rows), jnp.asarray(cols), block.reshape(-1)

    def _jacobian_bd(self, inner_states, globals_, constants, model, settings, n, nq, nc):
        n_dur = int(settings.get("nnodes_dur", n + 1))
        n_int = n_dur - 1
        dur = jnp.reshape(jnp.asarray(globals_.dur), ())
        nodes, prev = inner_states[1: n + 1], inner_states.q[0: n]
        jn, jp, jd = jax.vmap(jax.jacobian(lambda s, qp, d: self._residual_bd(s, qp, d, n_int, constants, model),
                                           argnums=(0, 1, 2)), in_axes=(0, 0, None))(nodes, prev, dur)
        block = jnp.concatenate([jn.q, jn.qd, jn.gc_model], axis=-1)                    # (n, nc, 2 nq + nc)
        ncol = 2 * nq + nc
        nvpn = int(model.opt_states.size())
        row = np.arange(n)[:, None] * nc
        rows_a = (row + np.repeat(np.arange(nc), ncol)[None, :]).reshape(-1)
        cols_a = ((np.arange(1, n + 1)[:, None]) * nvpn + np.tile(np.arange(ncol), nc)[None, :]).reshape(-1)
        rows_b = (row + np.repeat(np.arange(nc), nq)[None, :]).reshape(-1)
        cols_b = ((np.arange(n)[:, None]) * nvpn + np.tile(np.arange(nq), nc)[None, :]).reshape(-1)
        rows_c = (row + np.arange(nc)[None, :]).reshape(-1)
        cols_c = np.full(rows_c.shape, n_dur * nvpn)
        rows = np.concatenate([rows_a, rows_b, rows_c]); cols = np.concatenate([cols_a, cols_b, cols_c])
        data = jnp.concatenate([block.reshape(-1), jp.reshape(-1), jd.reshape(-1)])
        return jnp.asarray(rows), jnp.asarray(cols), data
