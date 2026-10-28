"""
Abstract base class for contact force laws.

A "contact" (a force law such as Hunt-Crossley) takes a set of geometry
pairs and turns each pair's penetration -- reported by the geometries via
BaseGeometry.penetration() -- into a contact force. It owns the physics of
response (stiffness, damping, friction) but none of the kinematics or overlap
math, which live on the geometries.

See biosym.model.contact.base_geometry.BaseGeometry for the geometry side.
"""

from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import numpy as np
import sympy


def sqrt(x):
    """Square root that works on both SymPy expressions and JAX values.

    A force law's `_pair_force` is evaluated twice over: symbolically, when
    `process_eom` lambdifies it, and numerically, when `forward_from_kinematics`
    runs it on values coming out of the RNEA recursion. The formulas are
    otherwise backend-agnostic already -- `.dot()`, arithmetic and broadcasting
    all behave the same on a `sympy.Matrix` and a `jnp` array -- so this one
    dispatch is what lets both paths share a single implementation of the
    physics rather than keeping two copies in step by hand.

    That matters more than it looks: a second, hand-written copy of a force law
    that silently drifts from the first is exactly the failure mode this
    codebase has paid for repeatedly.
    """
    # Dispatch on SymPy rather than on JAX: "is this a sympy object" is a stable
    # question, whereas the set of things JAX accepts (arrays, tracers, numpy
    # scalars, plain floats) is open-ended and would need revisiting.
    if isinstance(x, sympy.Basic):
        return sympy.sqrt(x)
    return jnp.sqrt(x)

from biosym.utils.useful_functions import rotation_matrix_xyz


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

    Attributes
    ----------
    pairs : list of (BaseGeometry, BaseGeometry)
        As passed in.
    geometries : list of BaseGeometry
        Unique geometries across all pairs, deduplicated by identity in
        first-seen order. build_kinematics is called once per entry, so a
        ground half-space shared by twenty spheres is built only once.
    bodies : list of str
        Unique real parent bodies that receive forces, first-seen order,
        excluding the "ground_frame" (the ground has no body origin /
        no force slot). This ordering is the contract: get_bodies() reports it
        and forward() must return per-body forces/moments in the same order.

    Notes
    -----
    The structural bookkeeping here (which bodies are involved, building
    geometry kinematics, summing forces onto bodies) is shared and concrete.
    Subclasses implement only the force-law-specific methods.

    See Also
    --------
    biosym.model.contact.contact_models.contact_springdamper.SpringDamper
    biosym.model.contact.contact_models.contact_huntcrossley.HuntCrossley
    """

    def __init__(self, pairs, **kwargs):
        if not pairs:
            raise ValueError(f"{type(self).__name__} requires at least one contact pair.")
        self.pairs = [tuple(p) for p in pairs]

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
        to size the external-force slots, so its ordering must
        match forward()'s output ordering.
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
        """Slot index of `body_name` within self.bodies, for building the
        body_indices arrays _aggregate_to_bodies consumes."""
        return self.bodies.index(body_name)

    def _build_geometries(self, model):
        """
        Build every unique geometry's symbolic kinematics exactly once.
        Concrete process_eom calls this first, before reading any pos_expr /
        normal_expr or calling penetration() (which needs the other geometry's
        normal_expr already populated). Runs at process_eom time -- the
        lambdify cost is paid once here, not inside the jitted forward.
        """
        for geometry in self.geometries:
            geometry.build_kinematics(model)

    def _aggregate_to_bodies(self, contributions, body_indices):
        """
        Sum per-contribution 3-vectors (forces or moments) onto the bodies,
        given which body each contribution acts on. Pure JAX (bincount under
        vmap) and differentiable in `contributions`, so it is safe inside the
        jitted/differentiated forward.

        Parameters
        ----------
        contributions : jax.Array, shape (n, 3)
        body_indices : array-like of int, shape (n,)
            Slot index (into self.bodies) for each contribution. Passed in,
            not stored, so a subclass can list a force and its equal-and-
            opposite reaction as two contributions aimed at two different
            bodies -- needed for sphere-sphere, where both bodies move.

        Returns
        -------
        jax.Array, shape (n_bodies, 3), in self.bodies order.
        """
        n_bodies = self.get_n_bodies()
        mapping = jnp.tile(jnp.asarray(body_indices), (3, 1))

        def _bincount(idx, weights):
            return jnp.bincount(idx, weights=weights, length=n_bodies)

        return jax.vmap(_bincount)(mapping, contributions.T).T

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
        _register_contact_model uses this to size default_inputs via
        np.zeros(get_n_states()). 0 for a memoryless penalty law.
        """

    @abstractmethod
    def get_n_constants(self):
        """
        Number of extra constants in the OWN sub-vector (constants.gc_model) --
        e.g. stiffness/damping/friction, if exposed as optimization constants
        rather than hardcoded into the symbolic force expression. 0 if
        hardcoded (the simplest first implementation).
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
        Build this force law's symbolic contribution. Called by model.py as
        gc_model.process_eom(self, body_weight=...), after the sympy model
        exists.

        Expected algorithm:
          1. self._build_geometries(model)               -- kinematics, once each
          2. for each (feature, other) in self.pairs:
                 pen = feature.penetration(other)         -- the standard dict
                 turn pen["depth"], pen["normal_velocity"],
                 pen["tangential_velocity"], pen["normal"] into a 3-vector
                 force on `feature` (and its reaction on `other`, where that
                 body moves)
          3. stack the per-pair force expressions and lambdify once (over
             model._symbols, plus the gc_model constant symbols if any are exposed),
             for fast evaluation in forward(). Geometry kinematics are
             functions of the main model vector; force parameters, if exposed,
             come from the gc_model constants.

        **kwargs carries options; body_weight (sum of body masses) is passed
        for parameter scaling, as in the old ContactPoints.
        """

    @abstractmethod
    def forward(self, states, constants, model):
        """
        Evaluate contact forces for the current state, aggregated per body.

        IMPORTANT: model.py registers this as
            jax.jit(jax.jacobian(partial(forward, model=self)))
        so forward is differentiated w.r.t. `states` and JIT-compiled. It must
        be pure JAX: build from jnp / lambdified-JAX expressions only, no
        Python branching on traced values, no in-place numpy on traced arrays.
        Static, structure-derived integer index arrays are fine.

        Reads: geometry kinematics via the lambdified expressions over the main
        model vector (s_flat / c_flat); any exposed force
        parameters via the contact sub-vector (constants.gc_model).

        Expected algorithm: evaluate the lambdified per-pair forces; form
        moment arms (geometry position minus its body origin, from
        model.run["FK"]) and cross with the force; sum to bodies via
        self._aggregate_to_bodies, dropping ground contributions.

        Returns
        -------
        (jax.Array, jax.Array)
            Forces and moments per body, global frame, in get_bodies() order.
            These fill the model's ext_forces / ext_torques slots -- the blank
            symbolic loads _create_eom baked into the EOM. The tuple is
            differentiated as a pytree by jax.jacobian.
        """

    # ------------------------------------------------------------------
    # Numeric evaluation from a caller's forward kinematics.
    # ------------------------------------------------------------------
    def kinematics_spec(self, model, body_order):
        """Static description of what forward_from_kinematics needs, built once.

        Resolves, per contact pair, which body the feature rides on, its offset
        and radius in that body's frame, and the ground plane's point and
        normal. Nothing here depends on q, so it is plain Python/NumPy and is
        computed at build time.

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
        from biosym.utils import useful_functions as uf

        body_keys = list(body_order)
        features, surfaces = [], []
        for feature, other in self.pairs:
            if other.parent_body != "ground_frame":
                raise NotImplementedError(
                    f"forward_from_kinematics handles ground-fixed surfaces only, but "
                    f"'{other.name}' rides on body '{other.parent_body}'. A moving "
                    "surface (a treadmill belt, a tilting platform) needs its own "
                    "kinematics passed in; use the symbolic forward() path for it."
                )
            features.append(feature)
            surfaces.append(other)

        plane = surfaces[0]
        # A ground-fixed half-space has constant position and normal, so they are
        # built here the same way ContactHalfSpace.build_kinematics does
        # (OpenSim: outward normal is local -X, rotated by `orientation`) rather
        # than by evaluating its lambdified symbolic expressions.
        normal = uf.rotation_matrix_xyz(plane.orientation) @ np.array([-1.0, 0.0, 0.0])

        return {
            "feature_body": np.array([body_keys.index(f.parent_body) for f in features], dtype=int),
            "feature_slot": np.array([self._body_index(f.parent_body) for f in features], dtype=int),
            "offset": np.array([f.pos for f in features], dtype=float),
            "radius": np.array([float(getattr(f, "radius", 0.0)) for f in features], dtype=float),
            "plane_pos": np.array(plane.pos, dtype=float),
            "plane_normal": np.asarray(normal, dtype=float),
            "features": features,
        }

    def forward_from_kinematics(self, spec, rotations, positions, velocities):
        """Contact forces from forward kinematics the caller already computed.

        The symbolic `forward()` above gets each contact point's position and
        velocity from a lambdified SymPy expression that re-derives that point's
        entire forward kinematics. Any caller running a kinematic recursion --
        RNEA, ABA -- has already computed exactly that, per body, and can hand it
        over instead:

            pos = p_body + R.T @ r
            vel = R.T @ (v_O + omega x r)

        which is the same quantity as a handful of array operations rather than
        an unrolled scalar expression graph. On a 3D model that is the difference
        between a Jacobian that takes minutes to compile and one that takes
        seconds (EXPERIMENTS.md 3.4).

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
        plane_pos = jnp.asarray(spec["plane_pos"])
        plane_normal = jnp.asarray(spec["plane_normal"])

        forces, moments = [], []
        for i, feature in enumerate(spec["features"]):
            body = int(spec["feature_body"][i])
            rotation = rotations[body]
            body_pos = positions[body]
            offset = jnp.asarray(spec["offset"][i])

            omega = velocities[body][0:3, 0]
            v_origin = velocities[body][3:6, 0]

            point_pos = body_pos + rotation.T @ offset
            point_vel = rotation.T @ (v_origin + jnp.cross(omega, offset))

            # The same decomposition BaseGeometry._penetration_against_plane and
            # _penetration_decompose perform symbolically. The plane is
            # ground-fixed, so its own velocity is zero.
            gap = jnp.dot(point_pos - plane_pos, plane_normal)
            depth = spec["radius"][i] - gap
            normal_speed = jnp.dot(point_vel, plane_normal)
            pen = {
                "depth": depth,
                "normal_velocity": -normal_speed,
                "normal": plane_normal,
                "tangential_velocity": point_vel - normal_speed * plane_normal,
            }

            force = self._pair_force(pen, feature)
            forces.append(force)
            moments.append(jnp.cross(point_pos - body_pos, force))

        force_stack = jnp.stack(forces)
        moment_stack = jnp.stack(moments)
        return (self._aggregate_to_bodies(force_stack, spec["feature_slot"]),
                self._aggregate_to_bodies(moment_stack, spec["feature_slot"]))

    @abstractmethod
    def reset(self):
        """Reset any internal/hidden state (no-op for memoryless laws)."""

    @abstractmethod
    def plot(self, states, model, mode, ax, **kwargs):
        """Visualize the contact geometries and resulting forces."""
