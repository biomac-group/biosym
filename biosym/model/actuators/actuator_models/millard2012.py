import os

import jax
import jax.numpy as jnp
import numpy as np

from biosym.model.actuators.actuator_models.hill2d import Hill2d
from biosym.utils.plotting import slope_to_global

# OpenSim Millard2012EquilibriumMuscle defaults, used whenever a muscle's XML
# doesn't override the corresponding curve/dynamics parameter.
_DEFAULT_TACT = 0.01  # activation_time_constant [s]
_DEFAULT_TDEACT = 0.04  # deactivation_time_constant [s]
_DEFAULT_VMAX = 10.0  # max_contraction_velocity, in optimal-fiber-lengths/s
_DEFAULT_TENDON_STRAIN_AT_FMAX = 0.049  # FmaxTendonStrain
_DEFAULT_FIBER_STRAIN_AT_FMAX = 0.6  # FiberForceLengthCurve default strain_at_one_norm_force
_DEFAULT_ECCENTRIC_MULTIPLIER = 1.4  # ForceVelocityCurve default max_eccentric_velocity_force_multiplier
_DEFAULT_FIBER_DAMPING = 0.1  # Millard2012EquilibriumMuscle `fiber_damping`


def _build_curve_tables(muscle_dicts):
    """Stack every muscle's sampled curves into batched arrays, or None.

    Returns `{curve_name: {...arrays...}}` when *every* muscle carries
    `_fitted_curves` (see `OsimParser._sample_millard_curves`), and None
    otherwise -- which is the normal case for `Thelen2003`, whose muscles are
    `Thelen2003Muscle` in the XML and so are not sampled. `Thelen2003` overrides
    `_muscle_equations_from_length` and never touches these, so its absence must
    not be an error at construction time.

    Every muscle is sampled on the same knot count, so unlike the path
    polynomials these need no ragged padding.
    """
    fits = [m["parameters"].get("_fitted_curves") for m in muscle_dicts]
    if not fits or any(f is None for f in fits):
        return None

    tables = {}
    for key in fits[0]:
        coeffs = np.array([f[key]["coeffs"] for f in fits])      # (n_act, n_int, 6)
        lo = np.array([f[key]["lo"] for f in fits])[:, None]
        hi = np.array([f[key]["hi"] for f in fits])[:, None]
        n_int = coeffs.shape[1]
        tables[key] = {
            "coeffs": jnp.array(coeffs),
            "lo": jnp.array(lo),
            "hi": jnp.array(hi),
            "dx": jnp.array((hi - lo) / n_int),
            "n_int": n_int,
            "v_lo": jnp.array([f[key]["end_value"][0] for f in fits])[:, None],
            "v_hi": jnp.array([f[key]["end_value"][1] for f in fits])[:, None],
            "d_lo": jnp.array([f[key]["end_slope"][0] for f in fits])[:, None],
            "d_hi": jnp.array([f[key]["end_slope"][1] for f in fits])[:, None],
        }
    return tables


def _power_table(u, max_degree):
    """[u^0, u^1, ..., u^max_degree] stacked along a new axis.

    Built by repeated multiplication rather than `jnp.power(u, e)` because the
    exponents are small integers and `u` passes through `jax.grad`: `u ** 0` has
    a derivative of `0 * u ** -1`, which is NaN at u = 0, and u = 0 is not an
    edge case here -- it is the default pose, the single most-visited value.

    u : (..., n_samples). Returns (..., max_degree + 1, n_samples).
    """
    powers = [jnp.ones_like(u)]
    for _ in range(max_degree):
        powers.append(powers[-1] * u)
    return jnp.stack(powers, axis=-2)


class Millard2012(Hill2d):
    """
    Millard et al. (2012)-style equilibrium muscle model (OpenSim's
    Millard2012EquilibriumMuscle), for OpenSim-sourced (.osim) models.

    Reuses Hill2d's direct-collocation constraint/Jacobian/activation-dynamics
    machinery unchanged (`constraints`, `jacobian`, `_activation_pred`,
    `_periodic_actuator_mirror`, `get_n_constraints*`, `get_nnz`) since those only
    depend on `muscle_equations()`'s (F_ce, F_see, F_pee) outputs and the shared
    state layout [Lce, a, e] per muscle -- both identical here. Like Hill2d,
    Lce_dot is *not* a state: it's derived as the backward-Euler derivative of
    Lce (see `forward()`/Hill2d's own `constraints()`/`jacobian()`), not an
    independent decision variable -- storing it as one would leave it
    unconstrained (nothing would tie it to Lce's actual trajectory). What
    differs from Hill2d:

    - The four constitutive curves are **OpenSim's own**, sampled from each
      muscle's `ActiveForceLengthCurve`/`FiberForceLengthCurve`/
      `TendonForceLengthCurve`/`ForceVelocityCurve` objects during parsing and
      evaluated here as C2 quintic-Hermite splines (see `_eval_curve` and
      `OsimParser._sample_millard_curves`). They are not approximated: an earlier
      version of this class used a fixed-width Gaussian, a hand-rolled Hill
      hyperbola and a quadratic tendon with *hardcoded* shape constants, which
      silently ignored whatever the model file specified.

      Two consequences worth knowing. Curve parameters now come from the muscle
      itself, so a model that overrides e.g. `strain_at_one_norm_force` is
      honoured. And because OpenSim extrapolates these curves **linearly**
      outside their domain, every one of them is bounded for any input -- which
      is why this model cannot reproduce the NaN-gradient defect that Thelen's
      unbounded exponential tendon had (`muscle_model_review.md`, C4).
    - Pennation angle (constant-fiber-width assumption) couples fiber and
      tendon force/length, absent from Hill2d.
    - Muscle-tendon length vs. joint angle is a per-crossed-coordinate
      polynomial fit to real OpenSim path geometry (`OsimParser._fit_muscle_paths`,
      run automatically for a muscle whose model has no path yet, or by `BiosymModel.fit_muscle_paths`), not a hand-specified constant moment
      arm -- so the "moment arm" is the polynomial's analytic derivative,
      evaluated at the current joint angles, rather than a fixed matrix.
    """

    # The muscle path comes from `OsimParser._fit_muscle_paths` (a ``_fitted_path`` in every muscle dict). The model
    # builds only fits what a class with this flag set needs (see `actuator_parser.muscle_path_fit_needed`).
    requires_fitted_path = True

    def __init__(self, muscle_dicts, joint_names) -> None:
        # Intentionally does NOT call Hill2d.__init__: the OSIM muscle dict
        # format (from actuator_parser.get_from_osim) is unrelated to Hill2d's
        # custom-XML <muscle momentarm=...> format.
        self.muscles_dict = muscle_dicts
        self.n_actuators = len(muscle_dicts)
        self.names = [m["name"] for m in muscle_dicts]

        for m in muscle_dicts:
            if "_fitted_path" not in m["parameters"]:
                raise ValueError(
                    f"Millard2012 muscle '{m['name']}' has no fitted path data. "
                    "Build the model with BiosymModel(..., fit_muscle_paths=None or True) "
                    "(not False) so muscle-tendon "
                    "lengths can be derived from real OpenSim geometry."
                )

        def _p(m, key, default):
            return float(m["parameters"].get(key, default))

        def _curve(m, curve_name, key, default):
            curve = m["parameters"].get(curve_name, {})
            return float(curve.get(key, default)) if isinstance(curve, dict) else default

        self.muscle_constants = {
            "fmax": jnp.array([_p(m, "max_isometric_force", 0.0) for m in muscle_dicts])[:, jnp.newaxis],
            "lceopt": jnp.array([_p(m, "optimal_fiber_length", 0.1) for m in muscle_dicts])[:, jnp.newaxis],
            "lslack": jnp.array([_p(m, "tendon_slack_length", 0.1) for m in muscle_dicts])[:, jnp.newaxis],
            "alpha0": jnp.array([_p(m, "pennation_angle_at_optimal", 0.0) for m in muscle_dicts])[:, jnp.newaxis],
            "vmax": jnp.array([_DEFAULT_VMAX for _ in muscle_dicts])[:, jnp.newaxis],
            "Gmax": jnp.array(
                [_curve(m, "ForceVelocityCurve", "max_eccentric_velocity_force_multiplier",
                        _DEFAULT_ECCENTRIC_MULTIPLIER) for m in muscle_dicts]
            )[:, jnp.newaxis],
            "fiber_strain": jnp.array(
                [_curve(m, "FiberForceLengthCurve", "strain_at_one_norm_force",
                        _DEFAULT_FIBER_STRAIN_AT_FMAX) for m in muscle_dicts]
            )[:, jnp.newaxis],
            "tendon_strain": jnp.array([_DEFAULT_TENDON_STRAIN_AT_FMAX for _ in muscle_dicts])[:, jnp.newaxis],
            "Tact": jnp.array(
                [_p(m, "activation_time_constant", _DEFAULT_TACT) for m in muscle_dicts]
            )[:, jnp.newaxis],
            "Tdeact": jnp.array(
                [_p(m, "deactivation_time_constant", _DEFAULT_TDEACT) for m in muscle_dicts]
            )[:, jnp.newaxis],
        }
        # Tendon stiffness such that the quadratic term of F_see reaches Fmax
        # exactly at tendon strain == tendon_strain (mirrors Hill2d's kSEE).
        self.muscle_constants["k_see"] = 1.0 / (
            self.muscle_constants["tendon_strain"] ** 2 * self.muscle_constants["lslack"] ** 2
        )

        # --- Muscle-tendon length vs. joint angle: one multivariate polynomial
        # per muscle in the coordinates it crosses (see
        # `OsimParser._fit_muscle_paths`). Each muscle has its own coordinate
        # count and term count, so they are padded to a common (n_crossed,
        # n_terms) shape and evaluated as one batched expression -- the padding
        # is inert (all-zero exponents with a zero coefficient contribute
        # nothing to either length or derivative).
        #
        # Working in each muscle's own crossed coordinates, rather than densely
        # over all joints, is also what makes this affordable: gait3d's muscles
        # cross at most 4 of 33 coordinates.
        self._joint_names = list(joint_names)
        n_joints = len(self._joint_names)

        fits = [m["parameters"]["_fitted_path"] for m in muscle_dicts]
        if any("poly_by_coord" in f for f in fits):
            raise ValueError(
                "Millard2012: this model was built with the older separable "
                "per-coordinate path fit ('poly_by_coord'). Delete the cached "
                "model under ~/.biosym and rebuild so the multivariate fit is used."
            )

        # Muscles are grouped by how many coordinates they cross, and each group
        # gets arrays sized to its own polynomial. A single padded array would be
        # simpler, but term count is C(k+d, k) -- 8, 36, 120, 330 for k = 1..4 at
        # degree 7 -- so padding every muscle to the widest one makes the 78
        # muscles crossing three coordinates or fewer carry 330 terms each for
        # the sake of the 14 that need it. Grouping cuts the evaluated tensor
        # from 92x330 to about 12000 muscle-terms, roughly 2.5x.
        #
        # Within a group the padding that remains is inert: unused coordinate
        # slots are masked to u = 0 and unused terms carry a zero coefficient.
        L0 = np.zeros((self.n_actuators,))
        by_k = {}
        actuated_joints = set()
        for i, fit in enumerate(fits):
            L0[i] = fit["L0"]
            by_k.setdefault(max(len(fit["coords"]), 1), []).append(i)
            for coord_name in fit["coords"]:
                if coord_name in self._joint_names:
                    actuated_joints.add(coord_name)
        if len(actuated_joints) == 0:
            raise ValueError("Millard2012: no muscle actuates any known joint.")

        self._path_groups = []
        for k, members in sorted(by_k.items()):
            n_g = len(members)
            n_terms = max((len(fits[i]["coeffs"]) for i in members), default=1)
            n_terms = max(n_terms, 1)
            coord_index = np.zeros((n_g, k), dtype=int)
            coord_active = np.zeros((n_g, k))
            q0 = np.zeros((n_g, k))
            exponents = np.zeros((n_g, n_terms, k), dtype=int)
            coeffs = np.zeros((n_g, n_terms))
            for g, i in enumerate(members):
                fit = fits[i]
                for j, coord_name in enumerate(fit["coords"]):
                    if coord_name not in self._joint_names:
                        # Not a biosym degree of freedom (locked, or driven by a
                        # coupler constraint). Leaving the slot inactive pins its
                        # centred coordinate at 0, i.e. evaluates the fit with
                        # that coordinate at its default -- the same treatment
                        # the separable fit gave it by dropping the term.
                        continue
                    coord_index[g, j] = self._joint_names.index(coord_name)
                    coord_active[g, j] = 1.0
                    q0[g, j] = fit["q0"][j]
                n_t = len(fit["coeffs"])
                if n_t:
                    e_i = np.asarray(fit["exponents"], dtype=int).reshape(n_t, -1)
                    exponents[g, :n_t, :e_i.shape[1]] = e_i
                    coeffs[g, :n_t] = fit["coeffs"]
            exp_j = jnp.array(exponents)
            self._path_groups.append({
                "muscles": jnp.array(members),          # absolute muscle indices
                "n_crossed": k,
                "max_degree": int(exponents.max()) if exponents.size else 0,
                "coord_index": jnp.array(coord_index),
                "coord_active": jnp.array(coord_active)[..., jnp.newaxis],
                "q0": jnp.array(q0)[..., jnp.newaxis],
                "coeffs": jnp.array(coeffs),
                "exponents": exp_j,
                "exp_minus_one": jnp.maximum(exp_j - 1, 0),
                "exp_minus_two": jnp.maximum(exp_j - 2, 0),
                # Constant gather indices for pulling u_j^e out of the power
                # table; built once here rather than per evaluation.
                "gather_g": jnp.arange(n_g)[:, None, None],
                "gather_coord": jnp.arange(k)[None, None, :],
            })

        self.L0 = jnp.array(L0)[:, jnp.newaxis]
        self.actuated_joints = actuated_joints
        self._n_joints = n_joints

        # OpenSim's own constitutive curves, sampled into C2 splines. None for
        # Thelen2003, which overrides `_muscle_equations_from_length` and
        # supplies its own closed forms -- so this is not an error here.
        self._curves = _build_curve_tables(muscle_dicts)
        self._curve_gather = jnp.arange(self.n_actuators)[:, None]
        # OpenSim's Millard fibre damping (`fiber_damping`, default 0.1). It is
        # what makes the equilibrium well-posed, so it is read per muscle rather
        # than assumed.
        self.muscle_constants["beta"] = jnp.array(
            [float(m["parameters"].get("fiber_damping", _DEFAULT_FIBER_DAMPING))
             for m in muscle_dicts]
        )[:, jnp.newaxis]

        self.state_vector = (
            [f"Lce_{n}" for n in self.names]
            + [f"a_{n}" for n in self.names]
            + [f"e_{n}" for n in self.names]
        )
        self.idx = {
            "Lce": jnp.arange(0, self.n_actuators),
            "a": jnp.arange(self.n_actuators, 2 * self.n_actuators),
            "e": jnp.arange(2 * self.n_actuators, 3 * self.n_actuators),
        }
        self.bounds = {
            "states": {
                "min": jnp.concatenate((
                    0.2 * jnp.ones(self.n_actuators),  # Lce (normalized), avoid the singular pennation regime
                    0 * jnp.ones(self.n_actuators),
                    0 * jnp.ones(self.n_actuators),
                )),
                "max": jnp.concatenate((
                    type(self).state_bounds["lce_max"] * jnp.ones(self.n_actuators),
                    type(self).state_bounds["activation_max"] * jnp.ones(self.n_actuators),
                    type(self).state_bounds["excitation_max"] * jnp.ones(self.n_actuators),
                )),
            }
        }

    def get_actuators(self):
        return self.muscles_dict

    def get_n_actuators(self):
        return self.n_actuators

    def get_actuated_joints(self):
        return list(self.actuated_joints)

    def get_n_states(self):
        return len(self.state_vector)

    def get_n_constants(self) -> int:
        return 0

    def reset(self) -> None:
        """Resets the actuator behaviour (stateless: nothing to do)."""

    def process_eom(self, model):
        """No symbolic path-geometry compilation needed (unlike Hill2d): moment
        arms come from the fitted polynomials, not a symbolic FK reconstruction.
        Only invoke the base actuator bookkeeping."""
        from biosym.model.actuators.base_actuator import BaseActuator

        return BaseActuator.process_eom(self, model)

    def _eval_curve(self, name, x):
        """One sampled OpenSim curve at `x`. x: (n_actuators, n_samples).

        Piecewise quintic Hermite inside the curve's domain, linear outside it
        from the endpoint value and slope -- which is what OpenSim itself does,
        and is not merely a fallback: the tendon curve's domain ends at a
        normalized force of 0.667 and its linear region carries it to exactly 1.0
        at the muscle's `strain_at_one_norm_force`.

        Every branch is bounded for every input. The interval index is clipped
        and the local coordinate `t` is clamped to [0, 1], so the polynomial
        branch cannot run away even where it is discarded, and the outer
        branches are linear. That is deliberate: the same `jnp.where`-discards-
        the-value-but-not-the-derivative trap that produced NaN gradients in
        Thelen's exponential tendon (`muscle_model_review.md`, C4) applies to any
        branch whose unused side can blow up.
        """
        c = self._curves[name]
        inside_domain = (x >= c["lo"]) & (x <= c["hi"])
        t_raw = (x - c["lo"]) / c["dx"]
        idx = jnp.clip(jnp.floor(t_raw), 0, c["n_int"] - 1).astype(int)

        # `jnp.where` on the selection predicate, *not* `jnp.clip(t, 0, 1)`.
        # Clip splits its gradient 50/50 at a tie, and `t == 1` is a legitimate
        # interior value -- it is exactly `x == hi`. Clipping there silently
        # halved the derivative at the top of every curve's domain (measured:
        # 14.03 against OpenSim's 28.06 for the tendon). Here `t` is exact
        # wherever it is used and pinned to 0 where the result is discarded, so
        # the polynomial branch stays bounded for any input without touching the
        # derivative anywhere it matters.
        t = jnp.where(inside_domain, t_raw - idx, 0.0)

        coef = c["coeffs"][self._curve_gather, idx]      # (n_act, n_samples, 6)
        inside = coef[..., 5]
        for k in range(4, -1, -1):                       # Horner, lowest power last
            inside = inside * t + coef[..., k]

        below = c["v_lo"] + c["d_lo"] * (x - c["lo"])
        above = c["v_hi"] + c["d_hi"] * (x - c["hi"])
        return jnp.where(inside_domain, inside,
                         jnp.where(x < c["lo"], below, above))

    def _length_and_moment_arm(self, q):
        """q: (n_joints, n_samples). Returns:

        - Lm: (n_actuators, n_samples) -- muscle-tendon length, from the muscle's
          multivariate path polynomial in the coordinates it crosses.
        - moment_arm: (n_actuators, n_joints, n_samples) -- kept PER JOINT
          (not summed): forward() needs each crossed joint's own contribution to
          distribute tendon force to the right generalized coordinates. Equal to
          `-dLm/dq_j` of that same polynomial, so length and moment arm cannot
          disagree.

        `constraints()` uses only `Lm`, and XLA drops the moment-arm branch as
        dead code there -- the derivative work below is not paid twice.
        """
        n_samples = q.shape[-1]
        dtype = jnp.result_type(q.dtype, self.L0.dtype)
        Lm = jnp.zeros((self.n_actuators, n_samples), dtype=dtype)
        moment_arm = jnp.zeros((self.n_actuators, self._n_joints, n_samples),
                               dtype=dtype)

        for grp in self._path_groups:
            k = grp["n_crossed"]
            members = grp["muscles"]

            # Centred coordinates for this group's own crossed set. Inactive
            # padding slots are forced to 0 so their monomials (exponent > 0)
            # vanish and their derivative is masked out below.
            u = (q[grp["coord_index"]] - grp["q0"]) * grp["coord_active"]
            pows = _power_table(u, grp["max_degree"])  # (n_g, k, deg+1, n_samples)

            # sel[g, t, j, s] = u[g, j, s] ** exponents[g, t, j]
            sel = pows[grp["gather_g"], grp["gather_coord"], grp["exponents"]]
            term = jnp.prod(sel, axis=2)  # (n_g, T, n_samples)
            Lm = Lm.at[members, :].add(
                jnp.einsum("gt,gts->gs", grp["coeffs"], term), unique_indices=True)

            # d/du_j of a monomial: e_tj * u_j^(e_tj-1) * prod_{i != j} u_i^e_ti.
            # The shifted exponent is clamped at 0; the leading factor of e_tj
            # kills the terms where that clamp would have mattered.
            dsel = (grp["exponents"][..., jnp.newaxis]
                    * pows[grp["gather_g"], grp["gather_coord"], grp["exp_minus_one"]])
            for j in range(k):
                prod_j = dsel[:, :, j, :]
                for i in range(k):
                    if i != j:
                        prod_j = prod_j * sel[:, :, i, :]
                dLm_dq_j = jnp.einsum("gt,gts->gs", grp["coeffs"], prod_j)
                # Paired (muscle, joint) indices -- indexing the joint axis alone
                # would build the cross product of every muscle with every
                # muscle's joint. `.add`, not `.set`: inactive slots all point at
                # joint 0, and their contribution is masked to zero rather than
                # overwriting a real one.
                moment_arm = moment_arm.at[members, grp["coord_index"][:, j], :].add(
                    -dLm_dq_j * grp["coord_active"][:, j, :], unique_indices=True)

        return self.L0 + Lm, moment_arm

    # Upper bounds of the muscle states: normalised fibre length, activation and excitation. The physiological
    # default is activation and excitation at most 1; the BioMAC-Sim-Toolbox allows 5 for both (and a contraction state
    # up to 3), which lets a muscle exceed its maximum isometric force. Set from the model yaml with
    # `additional_parameters.actuators.state_bounds: {lce_max, activation_max, excitation_max}`, before the model is built.
    state_bounds = {"lce_max": 1.8, "activation_max": 1.0, "excitation_max": 1.0}

    # Analytic Jacobian of the joint torque (see forward), on by default. None: follow
    # the environment variable BIOSYM_FAST_MUSCLE_JACOBIAN ("0"/"false"/"no" turn it
    # off, anything else or unset leaves it on); a bool set here
    # (or by `additional_parameters.actuators.fast_torque_jacobian` in the model
    # yaml) wins. It is read when the forward pass is traced, so set it before the
    # model is built.
    fast_torque_jacobian = None

    def _fast_torque_enabled(self):
        flag = type(self).fast_torque_jacobian
        if flag is None:
            flag = os.environ.get("BIOSYM_FAST_MUSCLE_JACOBIAN", "1").lower() not in ("0", "false", "no")
        return bool(flag)

    def _length_moment_arm_hessian(self, q):
        """Muscle-tendon length, moment arms and the path polynomial's Hessian.

        Same polynomial and conventions as `_length_and_moment_arm`; additionally
        returns, per path group, ``d2Lm/dq_j dq_l`` so the derivative of the moment
        arms (``dM_ij/dq_k = -d2Lm_i/dq_j dq_k``) is available in closed form.

        Parameters
        ----------
        q : jax.Array
            Coordinates ``(n_joints, n_samples)``.

        Returns
        -------
        tuple
            ``Lm`` ``(n_actuators, n_samples)``, ``moment_arm``
            ``(n_actuators, n_joints, n_samples)`` and a list with one entry per
            path group: ``(muscles, coord_index, hessian)`` with ``hessian`` of shape
            ``(n_g, k, k, n_samples)``, zero in inactive slots.
        """
        n_samples = q.shape[-1]
        dtype = jnp.result_type(q.dtype, self.L0.dtype)
        Lm = jnp.zeros((self.n_actuators, n_samples), dtype=dtype)
        moment_arm = jnp.zeros((self.n_actuators, self._n_joints, n_samples), dtype=dtype)
        hessians = []
        for grp in self._path_groups:
            k = grp["n_crossed"]
            members = grp["muscles"]
            active = grp["coord_active"]                       # (n_g, k, 1)
            u = (q[grp["coord_index"]] - grp["q0"]) * active
            pows = _power_table(u, grp["max_degree"])
            sel = pows[grp["gather_g"], grp["gather_coord"], grp["exponents"]]       # (n_g, T, k, n_s)
            e = grp["exponents"][..., jnp.newaxis]
            d1 = e * pows[grp["gather_g"], grp["gather_coord"], grp["exp_minus_one"]]
            d2 = (e * (e - 1)) * pows[grp["gather_g"], grp["gather_coord"], grp["exp_minus_two"]]
            Lm = Lm.at[members, :].add(
                jnp.einsum("gt,gts->gs", grp["coeffs"], jnp.prod(sel, axis=2)), unique_indices=True)

            for j in range(k):
                prod_j = d1[:, :, j, :]
                for i in range(k):
                    if i != j:
                        prod_j = prod_j * sel[:, :, i, :]
                dLm_dq_j = jnp.einsum("gt,gts->gs", grp["coeffs"], prod_j)
                moment_arm = moment_arm.at[members, grp["coord_index"][:, j], :].add(
                    -dLm_dq_j * active[:, j, :], unique_indices=True)

            rows = []
            for j in range(k):
                cols = []
                for l in range(k):
                    if j == l:
                        prod = d2[:, :, j, :]
                        others = [i for i in range(k) if i != j]
                    else:
                        prod = d1[:, :, j, :] * d1[:, :, l, :]
                        others = [i for i in range(k) if i != j and i != l]
                    for i in others:
                        prod = prod * sel[:, :, i, :]
                    cols.append(jnp.einsum("gt,gts->gs", grp["coeffs"], prod) * active[:, j, :] * active[:, l, :])
                rows.append(jnp.stack(cols, axis=1))
            hessians.append((members, grp["coord_index"], jnp.stack(rows, axis=1)))
        return self.L0 + Lm, moment_arm, hessians

    def _forward_fast(self, states, constants, model):
        """Joint torque with an analytic derivative (see `forward`).

        The torque is ``tau_j = sum_i M_ij(q) F_i(Lm_i(q), Lce_i)`` with the
        tendon force ``F_i``. It depends on ``q`` and ``Lce`` only (not on the
        activation or the fibre velocity), so its Jacobian is

        * ``dtau_j/dLce_i = M_ij dF_i/dLce_i`` (one scalar per muscle times its
          moment-arm row), and
        * ``dtau_j/dq_k = -sum_i (H_i[j,k] F_i + M_ij M_ik dF_i/dLm_i)`` with ``H_i``
          the Hessian of the path polynomial (``dLm_i/dq_k = -M_ik``).

        A ``custom_jvp`` supplies exactly these coefficients, so reverse-mode
        differentiation costs a few small contractions instead of differentiating
        the path-polynomial gathers and scatters. Derivatives with respect to
        ``constants`` are not propagated (the constants are closed over).
        """
        if states.q.ndim < 2:
            q = states.q[:, jnp.newaxis]
            Lce = states.actuator_model[self.idx["Lce"]][:, jnp.newaxis]
        else:
            q = states.q.T
            Lce = states.actuator_model[:, self.idx["Lce"]].T

        def tendon_force(Lm, Lce_):
            zeros = jnp.zeros_like(Lce_)
            return self._muscle_equations_from_length(Lm, Lce_, zeros, zeros, constants, model)[1]

        def primal(q_, Lce_):
            Lm, M, hessians = self._length_moment_arm_hessian(q_)
            ones = jnp.ones_like(Lm)
            F, dF_dLm = jax.jvp(lambda x: tendon_force(x, Lce_), (Lm,), (ones,))
            _, dF_dLce = jax.jvp(lambda x: tendon_force(Lm, x), (Lce_,), (jnp.ones_like(Lce_),))
            tau = jnp.einsum("ijt,it->tj", M, F)
            return tau, M, F, dF_dLm, dF_dLce, hessians

        @jax.custom_jvp
        def torque(q_, Lce_):
            return primal(q_, Lce_)[0]

        @torque.defjvp
        def torque_jvp(primals, tangents):
            q_, Lce_ = primals
            dq, dLce = tangents
            tau, M, F, dF_dLm, dF_dLce, hessians = primal(q_, Lce_)
            n_j, n_s = q_.shape
            # sum_i M_ij M_ik dF_i/dLm_i, plus the Hessian term scattered per path group
            jq = -jnp.einsum("ijt,it,ikt->jkt", M, dF_dLm, M)
            for members, coord_index, hess in hessians:
                contrib = -hess * F[members][:, None, None, :]
                jq = jq.at[coord_index[:, :, None], coord_index[:, None, :], :].add(contrib)
            dtau = jnp.einsum("jkt,kt->tj", jq, dq) + jnp.einsum("ijt,it,it->tj", M, dF_dLce, dLce)
            return tau, dtau

        return torque(q, Lce)

    def forward(self, states, constants, model, states_prev=None, h=None):
        """states_prev/h: the previous node's states and the step size to it,
        used to derive fiber velocity as a backward-Euler finite difference of
        Lce -- same convention as Hill2d.forward() (see hill2d.py:407-424).
        None when there is no meaningful predecessor (node 0 of a
        non-periodic problem, a single-node equilibrium problem, or a caller
        outside the main dynamics-constraint evaluation) -- fiber velocity
        then falls back to zero, same as Hill2d."""
        if self._fast_torque_enabled():
            # The torque does not depend on the fibre velocity (only the tendon force
            # enters), so states_prev and h play no role in it or in its Jacobian.
            return self._forward_fast(states, constants, model)
        Lce = states.actuator_model[..., self.idx["Lce"]]
        if states_prev is not None:
            Lce_prev = states_prev.actuator_model[..., self.idx["Lce"]]
            L_ce_dot = (Lce - Lce_prev) / h
        else:
            L_ce_dot = jnp.zeros_like(Lce)
        _F_ce, F_see, _F_pee, moment_arm = self.muscle_equations(
            states, L_ce_dot, constants, model, return_moment_arm=True
        )
        # moment_arm: (n_actuators, n_joints, n_samples), F_see: (n_actuators, n_samples)
        # -> (n_samples, n_joints), matching Hill2d's forward() output contract.
        return jnp.einsum("ijt,it->tj", moment_arm, F_see)

    def muscle_equations(self, states, L_ce_dot, constants, model, return_moment_arm=False):
        """L_ce_dot: fiber velocity, in the same (un-transposed) layout as
        states.actuator_model[..., self.idx["Lce"]] -- i.e. shape (n_actuators,)
        for a single node or (n_samples, n_actuators) batched. Not read from
        states: supplied by the caller (forward(): backward-Euler from
        states_prev; constraints()/jacobian(), inherited from Hill2d: derived
        from the trajectory's own Lce history), matching Hill2d.muscle_equations'
        exact convention (see hill2d.py:430-462).

        The curves themselves live in `_muscle_equations_from_length`; this method
        only unpacks the states and evaluates the path polynomial.
        """
        if states.q.ndim < 2:
            Lce = states.actuator_model[self.idx["Lce"]][:, jnp.newaxis]
            Lce_dot = L_ce_dot[:, jnp.newaxis]
            a = states.actuator_model[self.idx["a"]][:, jnp.newaxis]
            q = states.q[:, jnp.newaxis]
        else:
            Lce = states.actuator_model[:, self.idx["Lce"]].T
            a = states.actuator_model[:, self.idx["a"]].T
            q = states.q.T
            Lce_dot = L_ce_dot.T

        # --- Muscle-tendon length & moment arm from the fitted path polynomial. ---
        Lm, moment_arm = self._length_and_moment_arm(q)

        forces = self._muscle_equations_from_length(Lm, Lce, a, Lce_dot, constants, model)
        if return_moment_arm:
            return (*forces, moment_arm)
        return forces

    def _muscle_equations_from_length(self, Lm, Lce, a, Lce_dot, constants, model):
        """(F_ce, F_see, F_pee) given muscle-tendon length directly.

        Split out of `muscle_equations` so the constraint Jacobian can be built
        structurally: with Lm an argument rather than something recomputed from
        `q`, the equilibrium residual is a scalar function of four scalars per
        muscle, and its partials come from four JVPs instead of one reverse pass
        per muscle (see `Hill2d._equilibrium_partials`). Everything below is
        `muscle_equations`'s own body, unchanged and elementwise -- no second
        copy of any curve.
        """
        Fmax = self.muscle_constants["fmax"]
        Lceopt = self.muscle_constants["lceopt"]
        Lslack = self.muscle_constants["lslack"]
        alpha0 = self.muscle_constants["alpha0"]
        vmax = self.muscle_constants["vmax"]

        if self._curves is None:
            raise ValueError(
                "Millard2012 has no sampled constitutive curves. They come from "
                "the muscle's own OpenSim curve objects during parsing "
                "(OsimParser._sample_millard_curves); a model cached before that "
                "existed will not have them. Delete the cached model under "
                "~/.biosym and rebuild."
            )

        # --- The four curves, read from OpenSim's own Millard2012 curve objects
        # rather than approximated. Each takes a different normalised argument,
        # and they are not interchangeable. ---
        F1 = self._eval_curve("active_force_length", Lce)          # norm fibre length
        F_pee = self._eval_curve("fiber_force_length", Lce)        # norm fibre length
        F2 = self._eval_curve("force_velocity", Lce_dot / vmax)    # norm fibre velocity
        F_damp = self.muscle_constants["beta"] * Lce_dot

        # --- Pennation (constant fiber "width" h = Lceopt sin(alpha0)). ---
        sin_alpha0 = jnp.sin(alpha0)
        sin_alpha = jnp.clip(sin_alpha0 / jnp.maximum(Lce, 0.2), -0.999, 0.999)
        cos_alpha = jnp.sqrt(1.0 - sin_alpha * sin_alpha)

        # --- Tendon: OpenSim's TendonForceLengthCurve takes *normalised tendon
        # length*, 1.0 at slack, not tendon strain. ---
        Lt = Lm - Lce * Lceopt * cos_alpha
        F_see = self._eval_curve("tendon_force_length", Lt / jnp.maximum(Lslack, 1e-9))

        # --- Active + damping fiber force, projected through pennation for
        # the equilibrium constraint (forward() uses tendon force F_see, which
        # already reflects that projection via the equilibrium constraint
        # solved for by the OCP: (F_ce + F_pee) * cos(alpha) == F_see). ---
        F_ce = a * F1 * F2 + F_damp

        return Fmax * F_ce * cos_alpha, Fmax * F_see, Fmax * F_pee * cos_alpha

    def plot(self, states, model, mode, ax, **kwargs):
        """Muscle-line visualization using the real OpenSim PathPointSet
        (straight lines between recorded via-points; ignores PathWrapSet, same
        documented simplification as the rest of the OSIM parser)."""
        import matplotlib.colors as mcolors

        case = kwargs.get("case", "3D")
        non_zero_axes = kwargs.get("non_zero_axes")
        slope_deg = kwargs.get("slope_deg", getattr(model, "slope_deg", None))

        if mode == "init":
            self._path_points_local = []
            for m in self.muscles_dict:
                pts = m["parameters"].get("GeometryPath", {}).get("PathPointSet", {}).get("objects", [])
                self._path_points_local.append([
                    (p.get("socket_parent_frame", "").split("/")[-1], np.array([float(v) for v in p["location"].split()]))
                    for p in pts
                    if "location" in p
                ])

            def _normalize_item(item):
                s = item.states if hasattr(item, "states") else item
                return s

            s0 = _normalize_item(states[0] if isinstance(states, list) else states)
            body_pos = {b["name"]: np.array(model.run["FK"](s0, model.default_constants)[i])
                        for i, b in enumerate(model.dicts["bodies"])}

            self.muscle_lines = []
            for path in self._path_points_local:
                pts = np.array([body_pos.get(body, np.zeros(3)) + local for body, local in path])
                pts = slope_to_global(pts, slope_deg)
                if case == "2D":
                    (l,) = ax.plot(pts[:, non_zero_axes[0]], pts[:, non_zero_axes[1]], color="0.6", linewidth=1.0)
                else:
                    (l,) = ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="0.6", linewidth=1.0)
                self.muscle_lines.append(l)
            return self.muscle_lines

        if mode == "update":
            return None  # Static rigid-body-frame path approximation: nothing to update per-frame.

        raise ValueError("Invalid mode. Must be 'init' or 'update'.")
