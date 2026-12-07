import jax.numpy as jnp
import numpy as np

from .millard2012 import Millard2012


class Gait3dMuscle(Millard2012):
    """
    The muscle of the BioMAC-Sim-Toolbox (``gait3d_pelvis213.c``, ``MuscleDynamics``), reproduced equation by equation.

    Lineage of the model: the 3-element Hill-type muscle of the Gait3d model of the BioMAC-Sim-Toolbox, itself descended
    from the muscle models of Gerritsen et al. (1998, Motor Control 2(3):206-220), McLean et al. (2003, J Biomech Eng
    125(6):864-874) and Ackermann & van den Bogert (2010, J Biomech 43(6):1055-1060). The equations below are those of
    ``gait3d_pelvis213.c``; the implicit formulation they are used in is that of van den Bogert et al. (2011, Procedia
    IUTAM 2:297-316).

    It shares the structure of `Millard2012` (states ``[Lce, a, e]``, activation dynamics, the collocation machinery) and
    replaces the two things that make a muscle model what it is:

    * **Contraction dynamics.** Active force-length ``exp(-((Lce - 1) / sqrt(kactive))^2)``; force-velocity with an
      activation-dependent maximal shortening speed, ``lambda = 0.5025 + 0.5341 a`` (Hill shortening branch, and a
      lengthening branch whose constant ``c3 = Vmax HillA (Flen - 1) / (HillA + 1)`` makes the slope match at zero
      velocity); passive fibre force ``k1 x + x^2 / kactive`` for ``x = Lce - 1 > 0``; quadratic tendon
      ``x / Fmax + (x / (0.04 lslack))^2`` for the stretch ``x`` in metres; viscous damping ``0.001 sdot``. The equilibrium
      is ``F_see = (a F1 F2 + F3) cos(p) + F5`` with ``cos(p) = s / Lce`` (constant fibre thickness).
    * **Muscle path.** The toolbox's own polynomial length model, with its coefficients read from the file, and its
      treatment outside the range the polynomial was fitted on: each power ``q^p`` is continued by its tangent line beyond
      the range (``qmax^(p-1) (p q - (p-1) qmax)``), so the length stays linear instead of exploding.

    * **Activation dynamics.** The toolbox's implicit Euler step with the current excitation and the He et al. rate
      ``u / Tact + (1 - u) / Tdeact`` (biosym's default is an exact exponential step from the previous node); its constraint
      Jacobian is built by autodiff.

    State bounds are the toolbox's (activation and excitation up to 5, fibre length up to 3), not biosym's default 1 and 1.8.

    The analytic torque Jacobian of `Millard2012` knows the plain polynomial only, so it is off for this class.

    The muscle data (``data_file``) is made from the ``.osim`` and managed as a cache by `gait3d_muscle_data`; a file with the
    toolbox's own table can be given instead (``muscle_data: file.npz`` in the model yaml).
    """

    HILL_A = 0.25
    UMAX = 0.04               # tendon strain at one Fmax
    fast_torque_jacobian = False
    # Its path is not the one `OsimParser` fits: the polynomial comes from the muscle data file, which `gait3d_muscle_data`
    # makes by its own (toolbox-style) fit of the .osim when the file is missing or stale, and reuses otherwise.
    requires_fitted_path = False

    def __init__(self, muscle_dicts, joint_names, data_file) -> None:
        data = np.load(data_file)
        names = [str(n) for n in data["names"]]
        index = {n: i for i, n in enumerate(names)}
        missing = [m["name"] for m in muscle_dicts if m["name"] not in index]
        if missing:
            raise ValueError(f"Gait3dMuscle: muscles {missing} are not in {data_file}.")
        coefs, expon, coords = data["coefs"], data["expon"], data["coords"]
        dicts = []
        for m in muscle_dicts:
            i = index[m["name"]]
            k = int(np.sum(coords[i] != ""))
            assert not expon[i, 0, :k].any(), "first polynomial term must be the constant"
            fit = {"L0": float(coefs[i, 0]), "coords": [str(c) for c in coords[i, :k]], "q0": [0.0] * k,
                   "exponents": expon[i, 1:, :k].tolist(), "coeffs": coefs[i, 1:].tolist(), "ranges": {}}
            dicts.append({**m, "parameters": {**m["parameters"], "_fitted_path": fit}})
        super().__init__(dicts, joint_names)

        rows = [index[n] for n in self.names]
        col = lambda key: jnp.asarray(np.asarray(data[key], dtype=float)[rows])[:, jnp.newaxis]
        mc = self.muscle_constants
        mc.update({"fmax": col("fmax"), "lceopt": col("lceopt"), "lslack": col("lslack"), "alpha0": col("pennatopt"),
                   "vmax": col("vmax"), "Tact": col("tact"), "Tdeact": col("tdeact"), "Gmax": col("flen"),
                   "gamma": col("kactive")})       # gamma: only the Bhargava cost reads it (width = sqrt(gamma))
        mc["width"] = jnp.sqrt(mc["gamma"])

        # the toolbox's state bounds (s in [-1, 3], here the fibre length from s >= 0; activation and excitation in [0, 5]),
        # unless the model yaml sets `state_bounds` itself
        n = self.n_actuators
        lce_min = jnp.maximum(0.2, 1.01 * jnp.sin(mc["alpha0"][:, 0]))
        asked = type(self).state_bounds
        default = {"lce_max": 3.0, "activation_max": 5.0, "excitation_max": 5.0}
        up = default if asked == Millard2012.state_bounds and asked == {"lce_max": 1.8, "activation_max": 1.0, "excitation_max": 1.0} else asked
        self.bounds = {"states": {"min": jnp.concatenate((lce_min, jnp.zeros(n), jnp.zeros(n))),
                                  "max": jnp.concatenate((up["lce_max"] * jnp.ones(n), up["activation_max"] * jnp.ones(n),
                                                          up["excitation_max"] * jnp.ones(n)))}}

        # range of the fit of every crossed coordinate, for the linear continuation outside it
        dof_names = [str(n) for n in data["dof_names"]]
        ranges = np.asarray(data["range_muscle_moment"], dtype=float)
        for grp in self._path_groups:
            lo = np.full(grp["coord_index"].shape, -1e3)
            hi = np.full(grp["coord_index"].shape, 1e3)
            for g, mi in enumerate(np.asarray(grp["muscles"])):
                for j, c in enumerate(coords[rows[mi]]):
                    if c != "" and float(np.asarray(grp["coord_active"])[g, j, 0]) > 0:
                        lo[g, j], hi[g, j] = ranges[dof_names.index(str(c))]
            grp["lo"], grp["hi"] = jnp.asarray(lo)[..., jnp.newaxis], jnp.asarray(hi)[..., jnp.newaxis]

    # ------------------------------------------------------------------ activation dynamics
    def _activation_residual(self, a_curr, e_curr, a_prev, e_prev, h):
        """Backward Euler of the toolbox's activation ODE: ``(a - a_prev) / h = rate(e) (e - a)``, all at the current node,
        with the rate of He et al. (1991), ``e / Tact + (1 - e) / Tdeact``."""
        Tact = self.muscle_constants["Tact"].squeeze(-1)
        Tdeact = self.muscle_constants["Tdeact"].squeeze(-1)
        rate = e_curr / Tact + (1.0 - e_curr) / Tdeact
        return a_curr - a_prev - h * rate * (e_curr - a_curr)

    # ------------------------------------------------------------------ muscle path
    @staticmethod
    def _power_tables(u, lo, hi, max_degree):
        """Values and derivatives of ``q^p`` (p = 0..max_degree), continued linearly outside ``[lo, hi]`` as in the toolbox."""
        values, slopes = [jnp.ones_like(u), u], [jnp.zeros_like(u), jnp.ones_like(u)]
        for p in range(2, max_degree + 1):
            inside, d_inside = u ** p, p * u ** (p - 1)
            below, d_below = lo ** (p - 1) * (p * u - (p - 1) * lo), p * lo ** (p - 1) * jnp.ones_like(u)
            above, d_above = hi ** (p - 1) * (p * u - (p - 1) * hi), p * hi ** (p - 1) * jnp.ones_like(u)
            values.append(jnp.where(u < lo, below, jnp.where(u < hi, inside, above)))
            slopes.append(jnp.where(u < lo, d_below, jnp.where(u < hi, d_inside, d_above)))
        return jnp.stack(values, axis=2), jnp.stack(slopes, axis=2)

    def _length_and_moment_arm(self, q):
        """Muscle-tendon length ``(muscles, samples)`` and moment arms ``(muscles, joints, samples)`` of the toolbox path model."""
        n_samples = q.shape[-1]
        dtype = jnp.result_type(q.dtype, self.L0.dtype)
        Lm = jnp.zeros((self.n_actuators, n_samples), dtype=dtype)
        moment_arm = jnp.zeros((self.n_actuators, self._n_joints, n_samples), dtype=dtype)
        for grp in self._path_groups:
            k, members = grp["n_crossed"], grp["muscles"]
            u = q[grp["coord_index"]] * grp["coord_active"]
            values, slopes = self._power_tables(u, grp["lo"], grp["hi"], max(grp["max_degree"], 1))
            sel = values[grp["gather_g"], grp["gather_coord"], grp["exponents"]]            # (n_g, T, k, S)
            dsel = slopes[grp["gather_g"], grp["gather_coord"], grp["exponents"]]
            Lm = Lm.at[members, :].add(jnp.einsum("gt,gts->gs", grp["coeffs"], jnp.prod(sel, axis=2)), unique_indices=True)
            for j in range(k):
                prod_j = dsel[:, :, j, :]
                for i in range(k):
                    if i != j:
                        prod_j = prod_j * sel[:, :, i, :]
                dLm_dq_j = jnp.einsum("gt,gts->gs", grp["coeffs"], prod_j)
                moment_arm = moment_arm.at[members, grp["coord_index"][:, j], :].add(
                    -dLm_dq_j * grp["coord_active"][:, j, :], unique_indices=True)
        return self.L0 + Lm, moment_arm

    # ------------------------------------------------------------------ contraction dynamics
    def _muscle_equations_from_length(self, Lm, Lce, a, Lce_dot, constants, model):
        """(F_ce, F_see, F_pee) in newtons; the toolbox's imbalance is ``F_see - F_ce - F_pee`` over Fmax."""
        mc = self.muscle_constants
        Fmax, Lceopt, Lslack, alpha0, vmax = mc["fmax"], mc["lceopt"], mc["lslack"], mc["alpha0"], mc["vmax"]
        width, gmax = mc["width"], mc["Gmax"]

        sin_p = jnp.clip(jnp.sin(alpha0) / jnp.maximum(Lce, 0.2), -0.999, 0.999)
        cos_p = jnp.where(alpha0 < 0.01, 1.0, jnp.sqrt(1.0 - sin_p * sin_p))       # no pennation: s = Lce
        s = Lce * cos_p

        F1 = jnp.exp(-(((Lce - 1.0) / width) ** 2))
        lam = 0.5025 + 0.5341 * a
        c3 = vmax * self.HILL_A * (gmax - 1.0) / (self.HILL_A + 1.0)
        v_con, v_ecc = jnp.minimum(Lce_dot, 0.0), jnp.maximum(Lce_dot, 0.0)         # each branch only sees its own sign
        F2 = jnp.where(Lce_dot < 0.0,
                       (lam * vmax + v_con) / (lam * vmax - v_con / self.HILL_A),
                       (gmax * v_ecc + lam * c3) / (v_ecc + lam * c3))

        x = Lce - 1.0
        F3 = (Lceopt / Fmax) * x + jnp.maximum(x, 0.0) ** 2 / width ** 2            # linear 1 N/m + quadratic, kPEE = 1 / width^2
        stretch = Lm - s * Lceopt - Lslack
        k_see = 1.0 / (self.UMAX * Lslack) ** 2
        F4 = stretch / Fmax + k_see * jnp.maximum(stretch, 0.0) ** 2
        F5 = 0.001 * Lce_dot / cos_p                                                 # 0.001 sdot, sdot = Lcedot / cos(p)

        return Fmax * (a * F1 * F2 * cos_p + F5), Fmax * F4, Fmax * F3 * cos_p
