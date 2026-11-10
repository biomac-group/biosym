"""
Implicit ground contact: the contact forces are decision variables.

The BioMAC-Sim-Toolbox treats the contact forces as states tied to the contact law by constraints. This wraps any
explicit contact model (``huntcrossley``, ``springdamper``, ...) the same way:

* every body that receives contact forces gets six states, ``F_xyz`` [body weights] and ``M_xyz`` [body weights x m],
  the force and the moment about the body origin in the ground frame, as ``BaseContact.forward`` returns them;
* the dynamics (RNEA) read the *states* as the external loads, so the force law is not evaluated inside the
  differentiated dynamics;
* a constraint per node ties the states to the law, ``state - law(q, qd) / body_weight = 0``.

Consequences: contact forces enter the prior (and any other objective) as free variables with a tight constraint instead
of as a stiff function of ``q`` and ``qd``, and a stiff law no longer sits inside the dynamics residual's Jacobian.
Selected with ``implicit="true"`` on the ``<ground_contact_model>`` of a contact XML.

Which states carry the load is chosen with ``contact_states``:

* ``wrench`` (default): per body ``Fx Fy Fz Mx My Mz`` -- the force [body weights] and the moment about the body origin
  [body weights x m], both in the ground frame.
* ``cop``: per body ``Fx Fy Fz Rx Ry Rz My`` -- the force, the centre of pressure ``R`` [m] relative to the body origin in the
  ground frame, and the free moment ``My`` about the vertical [body weights x m]. The dynamics compute the moment as
  ``M = R x F + My e_y``. One more row per body ties ``R`` to the ground plane, ``Ry + y_origin = 0``, so there is one more
  state and one more constraint per body than with ``wrench``. ``R`` is bounded (``cop_bound``, default 1 m): where the
  force is zero the centre of pressure is undetermined and only the bounds keep it finite.
"""

import jax
import jax.numpy as jnp
import numpy as np

_COMPONENTS = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
_COP_COMPONENTS = ("Fx", "Fy", "Fz", "Rx", "Ry", "Rz", "My")
_F_EPS = 1e-3          # [body weights] below this the centre of pressure of an initial guess is set to the origin


class ImplicitContact:
    """Wraps a contact model ``inner`` and exposes its per-body forces and moments as states."""

    implicit = True

    def __init__(self, inner, velocity="instantaneous", states="wrench", cop_bound=1.0):
        if velocity not in ("instantaneous", "backward_difference"):
            raise ValueError(f"velocity must be 'instantaneous' or 'backward_difference', got {velocity!r}")
        if states not in ("wrench", "cop"):
            raise ValueError(f"contact_states must be 'wrench' or 'cop', got {states!r}")
        self.inner = inner
        self.bodies = list(inner.get_bodies())
        self.velocity = velocity
        self.states = states
        self.cop_bound = float(cop_bound)
        self._n_per_body = 6 if states == "wrench" else 7
        self._body_weight = None
        self._origin_idx = None
        # Set by the dynamics constraint when it builds this model's law rows inside its per-node residual, from RNEA's
        # own kinematics (see `law_rows`): this model then carries no constraints of its own.
        self.fused_law = False

    def __getattr__(self, name):
        # everything else (geometries, depth_fn, force_fn, plot, ...) is the wrapped law's
        if name in ("inner", "bodies", "_body_weight", "states", "cop_bound", "_n_per_body", "_origin_idx", "fused_law") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    # ---- structure
    def get_bodies(self):
        return list(self.bodies)

    def get_n_bodies(self):
        return len(self.bodies)

    def get_n_states(self):
        return self._n_per_body * len(self.bodies)

    def get_n_constants(self):
        return self.inner.get_n_constants()

    @property
    def state_vector(self):
        components = _COMPONENTS if self.states == "wrench" else _COP_COMPONENTS
        return [f"gc_{b}_{c}" for b in self.bodies for c in components]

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
    def _wrench(self, gc):
        """Force [BW] and moment about the body origin [BW m] per body, ``(..., bodies, 6)``, from the contact states."""
        block = gc.reshape(gc.shape[:-1] + (len(self.bodies), self._n_per_body))
        if self.states == "wrench":
            return block
        force, r, free = block[..., :3], block[..., 3:6], block[..., 6]
        moment = jnp.cross(r, force) + free[..., None] * jnp.array([0.0, 1.0, 0.0], dtype=block.dtype)
        return jnp.concatenate([force, moment], axis=-1)

    def forward(self, states, constants, model):
        """Forces and moments per body (ground frame, N and N m) read from the contact states."""
        block = self._wrench(jnp.asarray(states.gc_model)) * self._body_weight
        return block[..., :3], block[..., 3:]

    def state_bounds(self):
        """Lower and upper bound of the contact states of one node: +-1e3, and for ``cop`` the centre of pressure within
        ``cop_bound`` (``Ry`` within twice that)."""
        lo = np.full((len(self.bodies), self._n_per_body), -1e3)
        hi = np.full_like(lo, 1e3)
        if self.states == "cop":
            lo[:, 3:6], hi[:, 3:6] = -self.cop_bound, self.cop_bound
            lo[:, 4], hi[:, 4] = -2 * self.cop_bound, 2 * self.cop_bound
        return lo.reshape(-1), hi.reshape(-1)

    def _origin_height(self, q, constants):
        """Height of the contact bodies' origins, ``(bodies,)``."""
        if self._origin_idx is None:
            names = list(self.inner._kin.body_names)
            self._origin_idx = np.array([names.index(b) for b in self.bodies], dtype=int)
        _, p = self.inner._kin.poses(q, constants.filter("model").to_array())
        return p[self._origin_idx, 1]

    def _cop_from_wrench(self, wrench, origin_height):
        """Contact states ``cop`` that carry a wrench ``(..., bodies, 6)``; the centre of pressure on the ground plane."""
        force, moment = wrench[..., :3], wrench[..., 3:]
        loaded = jnp.abs(force[..., 1]) > _F_EPS
        fy = jnp.where(loaded, force[..., 1], 1.0)
        ry = -origin_height
        rz = jnp.where(loaded, (ry * force[..., 2] - moment[..., 0]) / fy, 0.0)
        rx = jnp.where(loaded, (moment[..., 2] + ry * force[..., 0]) / fy, 0.0)
        free = moment[..., 1] - rz * force[..., 0] + rx * force[..., 2]
        return jnp.concatenate([force, jnp.stack([rx, ry, rz], axis=-1), free[..., None]], axis=-1)

    def _gap_from(self, gc, law, origin_height):
        """State minus law per body, flattened; for ``cop`` the wrench rows plus the row putting the centre of pressure
        on the ground plane (``origin_height`` is the height of the contact bodies' origins)."""
        gc = jnp.asarray(gc).reshape(len(self.bodies), self._n_per_body)
        if self.states == "wrench":
            return (gc - law).reshape(-1)
        plane = gc[:, 4] + origin_height
        return jnp.concatenate([self._wrench(gc.reshape(-1)) - law, plane[:, None]], axis=-1).reshape(-1)

    def _gap(self, node, law, constants):
        """`_gap_from` for a node, with the origin heights from this model's own kinematics (only ``cop`` needs them)."""
        height = self._origin_height(node.q, constants) if self.states == "cop" else None
        return self._gap_from(node.gc_model, law, height)

    # ---- the law from kinematics a recursion already computed (RNEA)
    def law_spec(self, model, body_order):
        """Static description for `law_rows`, built once: the wrapped law's kinematics spec plus the index of every
        contact body in the caller's body order."""
        spec = dict(self.inner.kinematics_spec(model, body_order))
        spec["origin_caller"] = np.array([list(body_order).index(b) for b in self.bodies], dtype=int)
        return spec

    def law_rows(self, spec, rotations, positions, velocities, gc):
        """
        Rows ``contact state - law`` from the kinematics of the caller's recursion, instantaneous contact velocity.

        The wrapped law is evaluated from the per-body rotations, positions and spatial velocities RNEA computes anyway
        (`BaseContact.forward_from_kinematics`), so the rows need no kinematics pass of their own. They agree with
        `_residual` by construction, up to RNEA normalising the joint axes.

        Parameters
        ----------
        spec : dict
            From `law_spec`.
        rotations, positions, velocities : sequences indexed by body
            R(body <- ground), body origin in ground and body-frame spatial velocity ``[omega; v_O]`` as ``(6, 1)``.
        gc : array-like
            The contact states of the node.

        Returns
        -------
            The rows of one node, flattened per body as `_residual`, normalised by the body weight.
        """
        forces, moments = self.inner.forward_from_kinematics(spec, rotations, positions, velocities)
        law = jnp.concatenate([forces, moments], axis=-1) / self._body_weight
        height = None
        if self.states == "cop":
            height = jnp.stack([jnp.asarray(positions[i]).reshape(3)[1] for i in spec["origin_caller"]])
        return self._gap_from(gc, law, height)

    # ---- the law, normalised like the states
    def law(self, node, constants, model):
        """Contact law at one node, ``(bodies, 6)`` in body weights."""
        forces, moments = self.inner.forward(node, constants, model)
        return jnp.concatenate([forces, moments], axis=-1) / self._body_weight

    def initial_gc_states(self, states, constants, model):
        """Contact states that satisfy the law at every node of ``states`` (flat ``(nodes, 6 bodies)``)."""
        law = jax.vmap(lambda node: self.law(node, constants, model))(states)
        if self.states == "cop":
            law = self._cop_from_wrench(law, jax.vmap(lambda q: self._origin_height(q, constants))(jnp.asarray(states.q)))
        return law.reshape(law.shape[0], -1)

    # ---- constraints: state = law
    def _residual(self, node, constants, model):
        return self._gap(node, self.law(node, constants, model), constants)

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
        return self._gap(node, law, constants)

    def _first_node(self):
        # instantaneous: constrained on nodes 0..n-1; backward difference: on nodes 1..n (node 0 is the mirror of node n)
        return 1 if self.velocity == "backward_difference" else 0

    def get_n_constraints(self, model=None, settings=None, *args, **kwargs):
        if self.fused_law:
            return 0            # the rows are part of the dynamics constraint
        return self.get_n_states() * int(settings["nnodes"]) if settings is not None else 0

    def get_nnz(self, model, settings):
        if self.fused_law:
            return 0
        nq, nc = int(model.coordinates.n), self.get_n_states()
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
        nq, nc = int(model.coordinates.n), self.get_n_states()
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
