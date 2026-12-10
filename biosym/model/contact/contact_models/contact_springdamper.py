import jax.numpy as jnp
import numpy as np

from biosym.model.contact.base_contact import BaseContact


class SpringDamper(BaseContact):
    """
    Linear (Kelvin-Voigt) spring-damper contact with smoothed Coulomb
    friction -- the law the legacy yaml-based ContactPoints used.

    Normal force (linear in depth)::

        f_n = k_eff * x_+ * (1 + b * xdot) + grad_bias * x

    Friction (single-coefficient smoothed Coulomb)::

        F_f = -mu * f_n * vt / sqrt(|vt|^2 + v_reg^2)

    The grad_bias * x term is a small linear-in-raw-depth bias (legacy
    "point towards ground" term) that keeps a nonzero force gradient even
    where the smoothed x_+ has flattened out away from contact.

    Stiffness is body-weight scaled (k_eff = k * body_weight, with body_weight
    in Newtons i.e. mass * g) at process_eom time, matching the legacy code --
    the yaml k values are dimensionless multipliers, not physical stiffnesses.
    (Unlike HuntCrossley, whose `stiffness` is OpenSim's plane-strain modulus E*
    and whose actual coefficient is derived from it and the sphere radius.)

    Defined for points as well as spheres: unlike Hunt-Crossley, this law's
    coefficient does not vanish with radius, so a radius-0 ContactPoint is
    meaningful here. It is the law to reach for when a model has no sphere
    geometry.

    Application point: see BaseContact (application_point="contact" by
    default; "center" for the old behaviour).

    Parameters are hardcoded (plain floats in the force formula), so this law
    adds no states and no constants to the optimization.
    """

    def __init__(self, pairs, k, b, mu, eps_depth=1e-3, v_reg=1e-2, grad_bias=1e-1, **kwargs):
        super().__init__(pairs, **kwargs)
        self.k = float(k)
        self.b = float(b)
        self.mu = float(mu)
        self.eps_depth = float(eps_depth)
        self.v_reg = float(v_reg)
        self.grad_bias = float(grad_bias)
        self.k_eff = self.k  # set for real in process_eom (body-weight scaled)

    # ------------------------------------------------------------------
    # States / constants: all parameters hardcoded.
    # ------------------------------------------------------------------
    def get_n_states(self):
        return 0

    def get_n_constants(self):
        return 0

    def get_states(self):
        return []

    def get_constants(self):
        return []

    # ------------------------------------------------------------------
    # The spring-damper force formula, batched over pairs (pure JAX).
    # ------------------------------------------------------------------
    def _pair_force(self, pen):
        """(n_pairs, 3) contact force on each pair's feature, from the
        penetration dict of arrays. The reaction on a real-body `other` is
        added by BaseContact._contributions."""
        x = pen["depth"]
        xdot = pen["normal_velocity"]
        normal = pen["normal"]
        vt = pen["tangential_velocity"]

        # Smooth positive depth: ~x when penetrating, ~0 when clear.
        x_pos = 0.5 * (jnp.sqrt(x**2 + self.eps_depth**2) + x)

        # Linear elastic term with linear (velocity-proportional) damping,
        # plus a small bias linear in raw (unsmoothed) depth so a nonzero
        # gradient toward contact survives even where x_pos has flattened
        # out to ~0 (legacy "point towards ground" term).
        f_n = self.k_eff * x_pos * (1 + self.b * xdot) + self.grad_bias * x
        force_normal = f_n[:, None] * normal

        # Smoothed single-coefficient Coulomb friction.
        v_s_sq = jnp.sum(vt * vt, axis=1)
        force_friction = -self.mu * f_n[:, None] * vt / jnp.sqrt(v_s_sq + self.v_reg**2)[:, None]

        return force_normal + force_friction

    # ------------------------------------------------------------------
    # Setup.
    # ------------------------------------------------------------------
    def process_eom(self, model, **kwargs):
        # Body-weight scaling, as in the legacy ContactPoints. Done here (not
        # in __init__) because body_weight is only known at process_eom time.
        # Recompute from self.k each call so re-running can't double-scale.
        body_weight = kwargs.get("body_weight", 1.0)  # Newtons (mass * g)
        self.k_eff = self.k * body_weight

        # Geometry placement + static index arrays (numeric; nothing symbolic
        # is built, so adding geometries does not grow the compiled code).
        self._build_geometries(model)

    # forward(), force_fn/pos_fn/app_fn/kin_fn: see BaseContact.

    def reset(self):
        pass

    # ------------------------------------------------------------------
    # Visualization: contact points, force arrows, and body connections.
    # ------------------------------------------------------------------
    def plot(self, states, model, mode, ax, **kwargs):
        """Draw contact points, forces, and connections to their parent bodies.

        Parameters
        ----------
        states : States or SimState
            State sequence retained during initialization for frame updates.
        model : BiosymModel
            Model providing constants and body forward kinematics.
        mode : {"init", "update"}
            Create artists or update the retained artists.
        ax : matplotlib.axes.Axes
            Axes used for the contact drawing.
        **kwargs
            Display case, retained axes, frame index, slope angle, and optional
            force scale, as supplied by the stick-figure renderer.

        Returns
        -------
        tuple of lists or None
            Point, force, body-connection, and contact-connection artists during
            initialization. Updates modify those artists in place.
        """
        # Scale so that a one-body-weight force draws an arrow of a fixed
        # fraction of the model's size. A fixed metres-per-newton factor is
        # tuned to one animal and useless on another: 1e-3 gives a human a
        # 0.7 m arrow and a 34 g mouse one of 0.2 mm.
        factor = kwargs.get("force_scale")
        if factor is None:
            g_mag = float(np.abs(model.default_constants.g).max())
            body_weight = float(np.sum(model.default_constants.mass) * g_mag)
            span = max(ax.get_xlim()[1] - ax.get_xlim()[0], ax.get_ylim()[1] - ax.get_ylim()[0])
            factor = (0.25 * span / body_weight) if body_weight > 0 else 1e-3
        case = kwargs.get("case", "3D")
        non_zero_axes = kwargs.get("non_zero_axes", [0, 1])
        frame = kwargs.get("frame", 0)

        if mode == "init":
            # Store the full sequence + constants so update can slice by frame
            # (update is called with states=False).
            s = states.states if hasattr(states, "states") else states
            c = states.constants if hasattr(states, "constants") else model.default_constants
            self._plot_states = s
            self._plot_constants = c
            self._configure_plot_frame(kwargs.get("slope_deg"))

        # Pick one frame from the stored sequence.
        s = self._plot_states
        c = self._plot_constants
        s_frame = s[frame] if np.asarray(s.q).ndim > 1 else s

        s_flat = s_frame.filter("model").flatten()
        c_flat = c.filter("model").flatten()
        positions = self._to_plot_frame(self.pos_fn(*s_flat, *c_flat))
        forces = self._to_plot_frame(self.force_fn(*s_flat, *c_flat))
        body_positions = self._to_plot_frame(np.asarray(model.run["FK"](s_frame, c))[self._contrib_fk_idx])

        if mode == "init":
            self._plot_markers, self._plot_force_lines = [], []
            for i in range(positions.shape[0]):
                tip = positions[i] + factor * forces[i]
                if case == "2D":
                    a0, a1 = non_zero_axes
                    (m,) = ax.plot([positions[i, a0]], [positions[i, a1]], c="k", marker="o")
                    (fl,) = ax.plot([positions[i, a0], tip[a0]], [positions[i, a1], tip[a1]], c="darkgreen")
                else:
                    (m,) = ax.plot([positions[i, 0]], [positions[i, 1]], [positions[i, 2]], c="k", marker="o")
                    (fl,) = ax.plot(
                        [positions[i, 0], tip[0]], [positions[i, 1], tip[1]], [positions[i, 2], tip[2]], c="darkgreen"
                    )
                self._plot_markers.append(m)
                self._plot_force_lines.append(fl)

            # Connect each contact point to its parent body's origin.
            self._plot_body_lines = []
            for i in range(positions.shape[0]):
                if case == "2D":
                    a0, a1 = non_zero_axes
                    (bl,) = ax.plot(
                        [body_positions[i, a0], positions[i, a0]], [body_positions[i, a1], positions[i, a1]], c="k"
                    )
                else:
                    (bl,) = ax.plot(
                        [body_positions[i, 0], positions[i, 0]],
                        [body_positions[i, 1], positions[i, 1]],
                        [body_positions[i, 2], positions[i, 2]],
                        c="k",
                    )
                self._plot_body_lines.append(bl)

            # Connect contact points on the same body, including heel and toe.
            self._plot_cp_lines, self._cp_line_pairs = [], []
            for i in range(positions.shape[0]):
                for j in range(i + 1, positions.shape[0]):
                    if self._contrib_body_slot[i] != self._contrib_body_slot[j]:
                        continue
                    if case == "2D":
                        a0, a1 = non_zero_axes
                        (cl,) = ax.plot(
                            [positions[i, a0], positions[j, a0]], [positions[i, a1], positions[j, a1]], c="k"
                        )
                    else:
                        (cl,) = ax.plot(
                            [positions[i, 0], positions[j, 0]],
                            [positions[i, 1], positions[j, 1]],
                            [positions[i, 2], positions[j, 2]],
                            c="k",
                        )
                    self._plot_cp_lines.append(cl)
                    self._cp_line_pairs.append((i, j))

            self._plot_ground(ax, case, non_zero_axes)
            return self._plot_markers, self._plot_force_lines, self._plot_body_lines, self._plot_cp_lines

        if mode == "update":
            for i, (m, fl) in enumerate(zip(self._plot_markers, self._plot_force_lines)):
                tip = positions[i] + factor * forces[i]
                if case == "2D":
                    a0, a1 = non_zero_axes
                    m.set_data([positions[i, a0]], [positions[i, a1]])
                    fl.set_data([positions[i, a0], tip[a0]], [positions[i, a1], tip[a1]])
                else:
                    m.set_data([positions[i, 0]], [positions[i, 1]])
                    m.set_3d_properties(positions[i, 2])
                    fl.set_data([positions[i, 0], tip[0]], [positions[i, 1], tip[1]])
                    fl.set_3d_properties([positions[i, 2], tip[2]])

            for i, bl in enumerate(self._plot_body_lines):
                if case == "2D":
                    a0, a1 = non_zero_axes
                    bl.set_data([body_positions[i, a0], positions[i, a0]], [body_positions[i, a1], positions[i, a1]])
                else:
                    bl.set_data([body_positions[i, 0], positions[i, 0]], [body_positions[i, 1], positions[i, 1]])
                    bl.set_3d_properties([body_positions[i, 2], positions[i, 2]])

            for cl, (i, j) in zip(self._plot_cp_lines, self._cp_line_pairs):
                if case == "2D":
                    a0, a1 = non_zero_axes
                    cl.set_data([positions[i, a0], positions[j, a0]], [positions[i, a1], positions[j, a1]])
                else:
                    cl.set_data([positions[i, 0], positions[j, 0]], [positions[i, 1], positions[j, 1]])
                    cl.set_3d_properties([positions[i, 2], positions[j, 2]])
            return

        raise ValueError("Invalid mode. Must be 'init' or 'update'.")
