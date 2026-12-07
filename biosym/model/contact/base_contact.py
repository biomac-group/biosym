"""
Abstract base class for contact force laws.

A "contact" (a force law such as Hunt-Crossley) takes a set of geometry
pairs and turns each pair's penetration -- reported by the penetration rules
registered by the geometries (see base_geometry.register_penetration) -- into
a contact force. It owns the physics of response (stiffness, damping,
friction) but none of the overlap math, which lives with the geometries.

Everything is evaluated numerically in JAX, for all pairs at once:

  1. one pass over the body tree gives every body's rotation and origin
     (body_kinematics.BodyKinematics);
  2. every geometry's position (and plane normal) is its body's origin plus
     the body rotation times its fixed local offset (normal); velocities are
     J(q) qd, obtained with jax.jvp of the positions along qd;
  3. the penetration rules act on arrays holding all pairs of one type;
  4. the force law (subclass _pair_force) acts on those arrays.

So the compiled code grows with the number of bodies, not with the number of
contact geometries. (The former implementation built one symbolic SymPy
expression per geometry and lambdified them, which made every contact
geometry add to the compile time of every function using contact forces.)

Interfaces kept from the symbolic implementation, with the same signatures
and row orders, so no caller has to change::

  force_fn(*s_flat, *c_flat) -> (n_contrib, 3) force of each contribution
  pos_fn(*s_flat, *c_flat)   -> (n_contrib, 3) its geometry reference point
  app_fn(*s_flat, *c_flat)   -> (n_contrib, 3) the point the force acts at
  kin_fn(*s_flat, *c_flat)   -> (n_pairs, 6)   [tangential velocity | normal]
  depth_fn(*s_flat, *c_flat) -> (n_pairs,)     penetration depth (+ = penetrating)

s_flat / c_flat are states.filter('model').flatten() and
constants.filter('model').flatten(), i.e. the model._symbols order.
Contributions are ordered pair by pair: the pair's feature, then its `other`
unless that is the ground.

See biosym.model.contact.base_geometry.BaseGeometry for the geometry side.
"""

from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import numpy as np



from biosym.utils.useful_functions import rotation_matrix_xyz

from biosym.model.contact.base_geometry import get_penetration_rule
from biosym.model.contact.body_kinematics import BodyKinematics


class BaseContact(ABC):
    """
    Abstract base class for contact force laws.

    Parameters
    ----------
    pairs : list of (BaseGeometry, BaseGeometry)
        The contact pairs this force law acts on. Each pair is
        (feature, other): `feature` is the moving contact geometry whose body
        receives the force (a sphere/point on a limb); `other` is what it
        contacts (a ground half-space, or another sphere for self-collision).
        All pairs share this instance's force parameters -- pairs needing
        different parameters belong in separate BaseContact instances, which
        is the contact_parser's call.
    application_point : {"contact", "center"}, optional
        Where each pair's force is applied, i.e. which point its moment arm
        is measured to. "contact" (default) uses the contact point reported
        by the penetration rule, so a tangential (friction) force on a sphere
        produces its moment about the sphere center. "center" uses the
        feature's reference point. For a ContactPoint the two differ only by
        depth/2 along the normal.

    Attributes
    ----------
    pairs : list of (BaseGeometry, BaseGeometry)
        As passed in.
    geometries : list of BaseGeometry
        Unique geometries across all pairs, deduplicated by identity in
        first-seen order.
    bodies : list of str
        Unique real parent bodies that receive forces, first-seen order,
        excluding the "ground_frame". This ordering is the contract:
        get_bodies() reports it and forward() returns per-body forces/moments
        in the same order.
    """

    _APPLICATION_POINTS = ("contact", "center")

    def __init__(self, pairs, application_point="contact", **kwargs):
        if not pairs:
            raise ValueError(f"{type(self).__name__} requires at least one contact pair.")
        self.pairs = [tuple(p) for p in pairs]

        application_point = str(application_point).strip().lower()
        if application_point not in self._APPLICATION_POINTS:
            raise ValueError(
                f"{type(self).__name__}: application_point must be one of "
                f"{self._APPLICATION_POINTS}, got '{application_point}'."
            )
        self.application_point = application_point

        seen = set()
        self.geometries = []
        for feature, other in self.pairs:
            for g in (feature, other):
                if id(g) not in seen:
                    seen.add(id(g))
                    self.geometries.append(g)

        self.bodies = []
        for g in self.geometries:
            if g.parent_body != "ground_frame" and g.parent_body not in self.bodies:
                self.bodies.append(g.parent_body)

    # ------------------------------------------------------------------
    # Structural queries -- concrete, derivable from the pairs.
    # ------------------------------------------------------------------
    def get_bodies(self):
        """
        Bodies that receive contact forces, in slot order. Called by model.py
        to size the external-force slots, so its ordering must match
        forward()'s output ordering.
        """
        return list(self.bodies)

    def get_n_bodies(self):
        """Number of bodies that receive contact forces."""
        return len(self.bodies)

    def get_n_constraints(self, *args, **kwargs):
        """
        Number of explicit NLP constraints this force law adds. Defaults to 0:
        smooth penalty laws (Hunt-Crossley, spring-damper) impose none.
        """
        return 0

    def _body_index(self, body_name):
        """Slot index of `body_name` within self.bodies."""
        return self.bodies.index(body_name)

    # ------------------------------------------------------------------
    # Build: static index arrays, once, at process_eom time.
    # ------------------------------------------------------------------
    def _build_geometries(self, model):
        """
        Record every geometry's placement and build the static index arrays
        the numeric evaluation uses. Concrete process_eom calls this first.
        All of it is plain NumPy, baked into the traced functions as
        constants.
        """
        # Only the bodies that carry geometries (and their ancestors) are walked.
        self._kin = BodyKinematics(model, bodies=self.bodies)
        for g in self.geometries:
            g.build_kinematics(model, self._kin)
            g._owner = self

        nb = self._kin.n_bodies
        # Ground geometries point at an extra identity/zero "body" slot nb.
        self._geo_body = np.array(
            [g.body_index if g.body_index >= 0 else nb for g in self.geometries], dtype=np.int32)
        self._geo_local = np.stack([np.asarray(g.local_pos, float) for g in self.geometries])
        self._geo_local_normal = np.stack([np.asarray(g.local_normal, float) for g in self.geometries])
        self._geo_radius = np.array([g.get_radius() for g in self.geometries], dtype=float)

        where = {id(g): k for k, g in enumerate(self.geometries)}
        self._pair_f = np.array([where[id(f)] for f, _ in self.pairs], dtype=np.int32)
        self._pair_o = np.array([where[id(o)] for _, o in self.pairs], dtype=np.int32)

        # Pairs grouped by penetration rule; each group is evaluated as one
        # batch, then rows are put back in pair order.
        groups = {}
        for p, (f, o) in enumerate(self.pairs):
            key = (type(f).__name__, type(o).__name__)
            groups.setdefault(key, []).append(p)
        self._groups = [(get_penetration_rule(*key), np.array(idx, dtype=np.int32))
                        for key, idx in groups.items()]
        order = np.concatenate([idx for _, idx in self._groups])
        self._pair_perm = np.argsort(order).astype(np.int32)
        self._single_group_in_order = len(self._groups) == 1 and np.array_equal(order, np.arange(len(order)))

        # Contributions, in force_fn row order: each pair's feature (+F), then
        # its `other` (-F) unless that is the ground (no force slot).
        c_pair, c_geo, c_sign = [], [], []
        for p, (f, o) in enumerate(self.pairs):
            c_pair.append(p); c_geo.append(where[id(f)]); c_sign.append(1.0)
            if o.parent_body != "ground_frame":
                c_pair.append(p); c_geo.append(where[id(o)]); c_sign.append(-1.0)
        self._contrib_pair = np.array(c_pair, dtype=np.int32)
        self._contrib_geo = np.array(c_geo, dtype=np.int32)
        self._contrib_sign = np.array(c_sign, dtype=float)
        self._contrib_body_slot = np.array(
            [self._body_index(self.geometries[g].parent_body) for g in c_geo], dtype=np.int32)
        # Row of the receiving body's origin (moment arms); BodyKinematics
        # order is model.rigid_bodies order, the same order run["FK"] uses.
        self._contrib_fk_idx = np.array([self.geometries[g].body_index for g in c_geo], dtype=np.int32)

        # Layout of the flat argument list (model._symbols order) used by
        # force_fn / pos_fn / app_fn / kin_fn.
        self._nq = int(model.coordinates.n)
        self._nqd = int(model.speeds.n)
        self._n_state_syms = int(model.coordinates.n + model.speeds.n + model.accs.n
                                 + model.tau.n + model.ext_forces.n + model.ext_torques.n)

    # ------------------------------------------------------------------
    # Numeric evaluation (pure JAX).
    # ------------------------------------------------------------------
    def _geometry_kinematics(self, q, qd, consts):
        """
        Positions (n_geo, 3), velocities (n_geo, 3), normals (n_geo, 3) and
        angular velocities (n_geo, 3) of every geometry in the ground frame, and
        the body origins (n_bodies, 3). Velocities are J(q) qd, by forward-mode autodiff of the
        positions along qd: exact, and no symbolic derivative is needed.
        """
        nb = self._kin.n_bodies
        local = jnp.asarray(self._geo_local, dtype=q.dtype)
        local_n = jnp.asarray(self._geo_local_normal, dtype=q.dtype)

        def placed(qq):
            R, p = self._kin.poses(qq, consts)
            R = jnp.concatenate([R, jnp.eye(3, dtype=qq.dtype)[None]], axis=0)   # ground slot
            p = jnp.concatenate([p, jnp.zeros((1, 3), dtype=qq.dtype)], axis=0)
            Rg = R[self._geo_body]
            pos = p[self._geo_body] + jnp.einsum("gij,gj->gi", Rg, local)
            nrm = jnp.einsum("gij,gj->gi", Rg, local_n)
            return pos, nrm, p[:nb], Rg

        (pos, nrm, body_pos, Rg), (vel, _, _, Rg_dot) = jax.jvp(placed, (q,), (qd,))
        W = jnp.einsum("gij,gkj->gik", Rg_dot, Rg)               # Rdot R^T, skew: omega_hat in ground
        omega = 0.5 * jnp.stack([W[:, 2, 1] - W[:, 1, 2], W[:, 0, 2] - W[:, 2, 0],
                                 W[:, 1, 0] - W[:, 0, 1]], axis=1)
        return pos, vel, nrm, body_pos, omega

    def _pair_penetration(self, pos, vel, nrm, omega):
        """Standard penetration dict of arrays, one row per pair, pair order."""
        rad = jnp.asarray(self._geo_radius, dtype=pos.dtype)

        def side(g):
            return {"pos": pos[g], "vel": vel[g], "normal": nrm[g], "radius": rad[g], "omega": omega[g]}

        pens = [rule(side(self._pair_f[idx]), side(self._pair_o[idx])) for rule, idx in self._groups]
        if self._single_group_in_order:
            return pens[0]
        return {k: jnp.concatenate([p[k] for p in pens], axis=0)[self._pair_perm] for k in pens[0]}

    def _contributions(self, q, qd, consts):
        """
        Per-contribution forces F, application points A and geometry
        reference points P (each (n_contrib, 3)), the body origins, and the
        penetration dict.
        """
        pos, vel, nrm, body_pos, omega = self._geometry_kinematics(q, qd, consts)
        F, A, P, pen = self._contributions_from_geometry(pos, vel, nrm, omega)
        return F, A, P, body_pos, pen

    def _contributions_from_geometry(self, pos, vel, nrm, omega):
        """F, A, P and the penetration dict from geometry positions, velocities,
        normals and angular velocities (each (n_geo, 3)). Shared by the standalone evaluation above
        and by forward_from_kinematics, which gets them from RNEA instead."""
        pen = self._pair_penetration(pos, vel, nrm, omega)
        f_pair = self._pair_force(pen)                                   # (n_pairs, 3)
        if self.application_point == "contact":
            app_pair = pen["contact_point"]
        else:
            app_pair = pos[self._pair_f]
        F = f_pair[self._contrib_pair] * jnp.asarray(self._contrib_sign, dtype=f_pair.dtype)[:, None]
        A = app_pair[self._contrib_pair]
        P = pos[self._contrib_geo]
        return F, A, P, pen

    def _aggregate_to_bodies(self, contributions, body_indices):
        """
        Sum per-contribution 3-vectors (forces or moments) onto the bodies,
        given which body each contribution acts on.

        Returns
        -------
        jax.Array, shape (n_bodies, 3), in self.bodies order.
        """
        return jax.ops.segment_sum(contributions, jnp.asarray(body_indices),
                                   num_segments=self.get_n_bodies())

    def forward(self, states, constants, model):
        """
        Contact forces and moments per body, global frame, in get_bodies()
        order. Moments are about each body's origin, where model.py applies
        the external force. These fill the model's ext_forces / ext_torques
        slots.

        model.py registers this as jax.jit(forward) and
        jax.jit(jax.jacobian(forward)); it is pure JAX.
        """
        q = jnp.asarray(states.q)
        if q.ndim > 1:          # batched over nodes
            return jax.vmap(lambda s: self.forward(s, constants, model))(states)
        consts = constants.filter("model").to_array()
        F, A, _, body_pos, _ = self._contributions(q, jnp.asarray(states.qd), consts)
        moments = jnp.cross(A - body_pos[self._contrib_fk_idx], F)
        return (self._aggregate_to_bodies(F, self._contrib_body_slot),
                self._aggregate_to_bodies(moments, self._contrib_body_slot))

    # ------------------------------------------------------------------
    # Flat-argument interface (model._symbols order), kept for the callers
    # written against the lambdified functions: contact_share(_term),
    # no_slip, horizontal_spacing, manipulability_term, results, plotting.
    # ------------------------------------------------------------------
    def _eval_flat(self, which, x):
        """Evaluate one flat-interface output from the stacked argument vector."""
        q = x[: self._nq]
        qd = x[self._nq : self._nq + self._nqd]
        consts = x[self._n_state_syms :]
        if which in ("kin", "depth"):
            pos, vel, nrm, _, omega = self._geometry_kinematics(q, qd, consts)
            pen = self._pair_penetration(pos, vel, nrm, omega)
            if which == "depth":
                return pen["depth"]
            return jnp.concatenate([pen["tangential_velocity"], pen["normal"]], axis=1)
        F, A, P, _, _ = self._contributions(q, qd, consts)
        return {"force": F, "app": A, "pos": P}[which]

    def _flat_call(self, which, args):
        try:
            x = np.asarray(args, dtype=float)      # fails for traced values
        except Exception:
            # Called inside a traced (jitted / differentiated) function: inline.
            return self._eval_flat(which, jnp.stack([jnp.asarray(a) for a in args]))
        # Called eagerly (results, plotting): one compiled call instead of
        # hundreds of op-by-op dispatches. The compiled functions are cached
        # on the instance but not pickled (see __getstate__).
        cache = self.__dict__.setdefault("_jit_cache", {})
        if which not in cache:
            cache[which] = jax.jit(lambda v, _w=which: self._eval_flat(_w, v))
        return cache[which](jnp.asarray(x))

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_jit_cache", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # models cached before BodyKinematics.restrict existed walk every body; restrict them to the contact bodies
        kin = self.__dict__.get("_kin")
        if kin is not None and hasattr(kin, "restrict"):
            kin.restrict(self.bodies)

    def force_fn(self, *args):
        """(n_contrib, 3) force of each contribution, ground frame."""
        return self._flat_call("force", args)

    def pos_fn(self, *args):
        """(n_contrib, 3) reference point of each contribution's geometry."""
        return self._flat_call("pos", args)

    def app_fn(self, *args):
        """(n_contrib, 3) point each contribution's force acts at."""
        return self._flat_call("app", args)

    def kin_fn(self, *args):
        """(n_pairs, 6) per pair: [tangential (slip) velocity | contact normal]."""
        return self._flat_call("kin", args)

    def depth_fn(self, *args):
        """(n_pairs,) penetration depth of each pair (positive when
        penetrating, negative = gap), from geometry alone."""
        return self._flat_call("depth", args)

    def static_normal_force(self, depth):
        """
        Normal force (N) of this force law at rest, for given penetration
        depth(s): zero normal and tangential velocity. Used to translate a
        force threshold into the equivalent depth threshold for static
        problems (contact_share, mode "touch"). Shape follows `depth`, (n,).
        """
        d = jnp.atleast_1d(jnp.asarray(depth, dtype=float))
        n = d.shape[0]
        e = jnp.zeros((n, 3)).at[:, 1].set(1.0)       # any unit normal; magnitude is direction-free
        pen = {
            "depth": d,
            "normal_velocity": jnp.zeros(n),
            "tangential_velocity": jnp.zeros((n, 3)),
            "normal": e,
            "contact_point": jnp.zeros((n, 3)),
            "angular_velocity": jnp.zeros((n, 3)),
        }
        return self._pair_force(pen)[:, 1]

    # Per-geometry evaluation, used by BaseGeometry.get_position/get_velocity.
    def geometry_positions_velocities(self, states, constants):
        consts = constants.filter("model").to_array()
        pos, vel, _, _, _ = self._geometry_kinematics(jnp.asarray(states.q), jnp.asarray(states.qd), consts)
        return pos, vel

    def geometry_normals(self, states, constants):
        consts = constants.filter("model").to_array()
        _, _, nrm, _, _ = self._geometry_kinematics(jnp.asarray(states.q), jnp.asarray(states.qd), consts)
        return nrm

    def _configure_plot_frame(self, slope_deg):
        """Cache the model-to-global rotation used by contact visualization."""
        self._plot_rotation = rotation_matrix_xyz(
            [0.0, 0.0, float(slope_deg or 0.0)],
            force_2d=True,
            degrees=True,
        )

    def _to_plot_frame(self, values):
        """Rotate model-frame points or vectors into the global display frame."""
        return np.asarray(values) @ self._plot_rotation.T

    def _plot_ground(self, ax, case, non_zero_axes):
        """Draw the model-frame y=0 ground in the global display frame."""
        if case == "2D":
            floor_local = np.array([[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
            floor_global = self._to_plot_frame(floor_local)
            floor_x = floor_global[:, non_zero_axes[0]]
            floor_y = floor_global[:, non_zero_axes[1]]
            return ax.fill_between(
                floor_x,
                -10.0,
                floor_y,
                color="grey",
                alpha=0.5,
            )

        floor_x, floor_z = np.meshgrid(
            np.linspace(-5.0, 5.0, 10),
            np.linspace(-5.0, 5.0, 10),
        )
        floor_local = np.stack(
            (floor_x, np.zeros_like(floor_x), floor_z), axis=-1
        )
        floor_global = self._to_plot_frame(floor_local)
        return ax.plot_surface(
            floor_global[..., 0],
            floor_global[..., 1],
            floor_global[..., 2],
            color="grey",
            alpha=0.5,
        )

    # ------------------------------------------------------------------
    # Force-law-specific interface -- abstract.
    # ------------------------------------------------------------------
    @abstractmethod
    def get_n_states(self):
        """
        Number of extra states this force law adds to its OWN sub-vector
        (states.gc_model), separate from the main model state vector.
        0 for a memoryless penalty law.
        """

    @abstractmethod
    def get_n_constants(self):
        """
        Number of extra constants in the OWN sub-vector (constants.gc_model).
        0 if the parameters are hardcoded.
        """

    @abstractmethod
    def get_states(self):
        """Names of the extra gc_model states (length == get_n_states())."""

    @abstractmethod
    def get_constants(self):
        """Names of the extra gc_model constants (length == get_n_constants())."""

    @abstractmethod
    def process_eom(self, model, **kwargs):
        """
        Prepare this force law. Called by model.py as
        gc_model.process_eom(self, body_weight=...), after the model's body
        tree exists. Expected: set any model-dependent parameters, then call
        self._build_geometries(model).
        """

    def _pair_force(self, pen):
        """
        Contact force on each pair's feature, (n_pairs, 3), from the
        penetration dict of arrays (see base_geometry.register_penetration).
        Pure JAX, batched over pairs. The reaction on a real-body `other` is
        added by _contributions.

        Not abstract: a model that keeps its forces as states and ties them to its law by constraints (an implicit
        contact model) never evaluates a pairwise force law. A pair-law model must override it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} uses BaseContact's pairwise pipeline (forward / forward_from_kinematics) but does not "
            "implement _pair_force(pen). Implement it, or override forward() if the forces come from states."
        )

    # ------------------------------------------------------------------
    # Numeric evaluation from a caller's forward kinematics.
    # ------------------------------------------------------------------
    def kinematics_spec(self, model, body_order):
        """Static description of what forward_from_kinematics needs, built once.

        Maps this contact model's own body ordering (BodyKinematics, i.e.
        model.rigid_bodies order) to the caller's.

        Parameters
        ----------
        body_order : sequence of str
            Body names in *the caller's* indexing, i.e. the order its
            `rotations`/`positions`/`velocities` arrive in.

            Required, with no default, because the obvious default is wrong:
            `model.rigid_bodies` is depth-first per limb while RNEA's
            `body_specs` is ordered parents-before-children, so for gait2d they
            are ['pelvis', 'femur_r', 'tibia_r', 'foot_r', ...] against
            ['pelvis', 'femur_r', 'femur_l', 'tibia_r', ...]. Assuming they
            agree silently reads one body's kinematics for another -- which
            produces a plausible small error (0.1 N m in 734) rather than an
            obvious failure.
        """
        body_keys = list(body_order)
        missing = [n for n in self._kin.body_names if n not in body_keys]
        if missing:
            raise ValueError(
                f"forward_from_kinematics: bodies {missing} of the contact model are "
                f"not in the caller's body order {body_keys}.")
        return {"caller_index": np.array([body_keys.index(n) for n in self._kin.body_names], dtype=int)}

    def forward_from_kinematics(self, spec, rotations, positions, velocities):
        """Contact forces from forward kinematics the caller already computed.

        forward() derives every geometry's pose and velocity from this model's
        own kinematics (_geometry_kinematics). Any caller running a kinematic
        recursion -- RNEA, ABA -- has already computed exactly that, per body,
        and can hand it over instead:

            pos = p_body + R.T @ r
            vel = R.T @ (v_O + omega x r)
            nrm = R.T @ n_local

        which saves a second kinematics pass inside the differentiated function.
        On a 3D model that is the difference between a Jacobian that takes
        minutes to compile and one that takes seconds (EXPERIMENTS.md 3.4). The
        rest -- penetration rules, force law, application point -- is the shared
        _contributions_from_geometry, so both paths agree by construction.

        Parameters
        ----------
        spec : dict
            From kinematics_spec(), built once at registration time.
        rotations, positions, velocities : sequences indexed by body
            R(body <- ground); the body origin in ground; and the body-frame
            spatial velocity [omega; v_O] as a (6, 1) column -- i.e. exactly what
            RNEA's first pass carries.

        Returns
        -------
        (jax.Array, jax.Array)
            Forces and moments per body in get_bodies() order, in the ground
            frame with moments taken about each body's origin -- the same
            convention forward() returns.
        """
        order = spec["caller_index"]
        R = jnp.stack([jnp.asarray(rotations[i]) for i in order])               # (nb, 3, 3)
        p = jnp.stack([jnp.asarray(positions[i]).reshape(3) for i in order])    # (nb, 3)
        V = jnp.stack([jnp.asarray(velocities[i]).reshape(6) for i in order])   # (nb, 6)

        # Ground geometries ride on an extra identity/zero slot, as in
        # _geometry_kinematics.
        R = jnp.concatenate([R, jnp.eye(3, dtype=R.dtype)[None]], axis=0)
        p_ext = jnp.concatenate([p, jnp.zeros((1, 3), dtype=p.dtype)], axis=0)
        V = jnp.concatenate([V, jnp.zeros((1, 6), dtype=V.dtype)], axis=0)

        body = self._geo_body
        local = jnp.asarray(self._geo_local, dtype=p.dtype)
        local_n = jnp.asarray(self._geo_local_normal, dtype=p.dtype)
        Rg = R[body]                                      # R(body <- ground)
        omega, v_origin = V[body][:, 0:3], V[body][:, 3:6]
        pos = p_ext[body] + jnp.einsum("gji,gj->gi", Rg, local)
        vel = jnp.einsum("gji,gj->gi", Rg, v_origin + jnp.cross(omega, local))
        nrm = jnp.einsum("gji,gj->gi", Rg, local_n)
        omega_ground = jnp.einsum("gji,gj->gi", Rg, omega)

        F, A, _, _ = self._contributions_from_geometry(pos, vel, nrm, omega_ground)
        moments = jnp.cross(A - p[self._contrib_fk_idx], F)
        return (self._aggregate_to_bodies(F, self._contrib_body_slot),
                self._aggregate_to_bodies(moments, self._contrib_body_slot))

    @abstractmethod
    def reset(self):
        """Reset any internal/hidden state (no-op for memoryless laws)."""

    @abstractmethod
    def plot(self, states, model, mode, ax, **kwargs):
        """Visualize the contact geometries and resulting forces."""
