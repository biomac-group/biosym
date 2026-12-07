"""
The muscle actuator of MuJoCo (``dyntype/gaintype/biastype = muscle``) with a polynomial muscle path.

MuJoCo's muscle has a rigid tendon: the whole muscle-tendon length change over the actuator's ``lengthrange`` is mapped
onto the operating range ``range = [r0, r1]`` of normalised lengths, so the optimal length is
``L0 = (lr1 - lr0) / (r1 - r0)`` and the normalised length of a muscle-tendon length ``l`` is ``L = r0 + (l - lr0) / L0``.
The force (positive in tension) is

    F = fmax (a FL(L) FV(V) + FP(L)),    V = v / (L0 vmax),    v = dl/dt,

with MuJoCo's piecewise quadratic curves (``mju_muscleGain``, ``mju_muscleBias`` in ``engine_util_misc.c``), all C1:

* FL: zero outside ``[lmin, lmax]``, two half-quadratics on each side of ``L = 1`` that meet at the midpoints,
* FV: zero below ``V = -1``, ``(V + 1)^2`` up to ``V = 0``, then rising to ``fvmax`` at ``V = fvmax - 1``,
* FP: zero below ``L = 1``, a half-quadratic up to ``(1 + lmax) / 2`` (reaching ``fpmax / 2``), linear beyond.

The muscle-tendon length is a polynomial of the coordinates the muscle crosses, the same representation and the same
linear continuation outside the fitted range as `Gait3dMuscle` (a model converter fits it to the MuJoCo tendon geometry,
including its wrapping). The moment arms are its analytic derivatives, and the lengthening velocity is
``v = -sum_j r_j qd_j`` from the current node, so the contraction dynamics add no constraint and no state.

States per muscle: the activation ``a`` and the excitation ``e`` (MuJoCo's ``ctrl``), both in [0, 1]. They are tied by
MuJoCo's activation dynamics (``mju_muscleDynamics``, after Millard et al. 2013),

    da/dt = (e - a) / tau,   tau = tact (0.5 + 1.5 a) when activating, tdeact / (0.5 + 1.5 a) when deactivating,

with the switch between the two time constants smoothed by MuJoCo's quintic sigmoid of width ``tausmooth``,
``tau = tau_deact + (tau_act - tau_deact) sigmoid((e - a) / tausmooth + 0.5)``. MuJoCo switches hard when ``tausmooth``
is 0 (as in MS-Human-700); a hard switch has no derivative at ``e = a``, so a muscle with ``tausmooth`` 0 uses
``DEFAULT_TAUSMOOTH`` here. The ODE is discretised by backward Euler between consecutive nodes,
``a[i] - a[i-1] - h (e[i] - a[i]) / tau(a[i], e[i]) = 0`` (one constraint per muscle and interval, plus the periodic wrap
from the mirrored last node), and its Jacobian is assembled sparse: each row depends on ``a[i]``, ``e[i]``, ``a[i-1]``
and the duration only. A single-node problem pins ``e = a``.

``activation_dynamics = False`` (class switch, from the model yaml's ``additional_parameters.actuators.activation_dynamics``)
removes the excitation and the constraint: the activation is then a free variable at every node.

``muscle_constants`` exposes ``fmax`` and ``lceopt`` (= ``L0``), so ``effort_term`` can weight by muscle volume. For
``cot_term`` it also holds ``alpha0`` (0, MuJoCo has no pennation) and ``gamma``, the force-length width of the Bhargava
energy model, which MuJoCo's curve has no parameter for: it is the width of the Gaussian ``exp(-(L - 1)^2 / gamma)`` that
has the half-maximum width of MuJoCo's FL, ``(lmax - lmin) / 4`` on average of the two sides (a warning says so).
`get_lce` gives the fibre length and velocity (the rigid tendon's normalised length) that the energy model reads.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from .gait3d_muscle import Gait3dMuscle
from .millard2012 import Millard2012

# MuJoCo's defaults of the muscle shortcut (mjs_defaultActuator / <muscle>), used where an element leaves a value out.
DEFAULTS = {"range": (0.75, 1.05), "lmin": 0.5, "lmax": 1.6, "vmax": 1.5, "fpmax": 1.3, "fvmax": 1.2,
            "tact": 0.01, "tdeact": 0.04, "tausmooth": 0.0}
# Width of the activation/deactivation switch for muscles whose tausmooth is 0 (MuJoCo's hard switch).
DEFAULT_TAUSMOOTH = 0.05


def quintic_sigmoid(x):
    """MuJoCo's ``mju_sigmoid``: 0 below 0, 1 above 1, ``x^3 (3 x (2 x - 5) + 10)`` in between (C2)."""
    inner = x ** 3 * (3.0 * x * (2.0 * x - 5.0) + 10.0)
    return jnp.where(x <= 0.0, 0.0, jnp.where(x >= 1.0, 1.0, inner))


def activation_rate(a, e, tact, tdeact, tausmooth):
    """
    Evaluate MuJoCo's muscle activation dynamics ``da/dt`` (``mju_muscleDynamics`` with smooth switching).

    Parameters
    ----------
    a, e : jax.Array
        Activation and excitation, in [0, 1] (MuJoCo clamps them to that range; the bounds of the problem do here).
    tact, tdeact, tausmooth : jax.Array
        Activation and deactivation time constants [s] and the width of the switch between them (> 0).

    Returns
    -------
        ``(e - a) / tau`` [1/s].
    """
    tau_act = tact * (0.5 + 1.5 * a)
    tau_deact = tdeact / (0.5 + 1.5 * a)
    tau = tau_deact + (tau_act - tau_deact) * quintic_sigmoid((e - a) / tausmooth + 0.5)
    return (e - a) / tau


def gain_length(L, lmin, lmax):
    """
    Evaluate MuJoCo's active force-length curve.

    Parameters
    ----------
    L : jax.Array
        Normalised length.
    lmin, lmax : jax.Array
        Lower and upper end of the curve, broadcastable to ``L``.

    Returns
    -------
        FL in [0, 1], zero outside ``[lmin, lmax]``.
    """
    a = 0.5 * (lmin + 1.0)
    b = 0.5 * (1.0 + lmax)
    x1 = (L - lmin) / (a - lmin)
    x2 = (1.0 - L) / (1.0 - a)
    x3 = (L - 1.0) / (b - 1.0)
    x4 = (lmax - L) / (lmax - b)
    value = jnp.where(L <= a, 0.5 * x1 * x1,
                      jnp.where(L <= 1.0, 1.0 - 0.5 * x2 * x2,
                                jnp.where(L <= b, 1.0 - 0.5 * x3 * x3, 0.5 * x4 * x4)))
    return jnp.where((L >= lmin) & (L <= lmax), value, 0.0)


def gain_velocity(V, fvmax):
    """
    Evaluate MuJoCo's force-velocity curve.

    Parameters
    ----------
    V : jax.Array
        Lengthening velocity in units of ``L0 vmax`` (negative when shortening).
    fvmax : jax.Array
        Force multiplier at large lengthening velocity.

    Returns
    -------
        FV: 0 at ``V <= -1``, 1 at ``V = 0``, ``fvmax`` at ``V >= fvmax - 1``.
    """
    y = fvmax - 1.0
    shortening = (V + 1.0) ** 2
    lengthening = fvmax - (y - V) ** 2 / y
    return jnp.where(V <= -1.0, 0.0, jnp.where(V <= 0.0, shortening, jnp.where(V <= y, lengthening, fvmax)))


def bias_length(L, lmax, fpmax):
    """
    Evaluate MuJoCo's passive force-length curve.

    Parameters
    ----------
    L : jax.Array
        Normalised length.
    lmax, fpmax : jax.Array
        Upper end of the active curve and the passive force scale: FP is ``fpmax / 2`` at ``(1 + lmax) / 2`` and
        ``1.5 fpmax`` at ``lmax`` (checked against MuJoCo 3.x, which documents ``fpmax`` as the force at ``lmax``).

    Returns
    -------
        FP in units of fmax: zero below ``L = 1``, half-quadratic up to ``b = (1 + lmax) / 2``, linear beyond.
    """
    b = 0.5 * (1.0 + lmax)
    x = (L - 1.0) / (b - 1.0)
    return jnp.where(L <= 1.0, 0.0, jnp.where(L <= b, fpmax * 0.5 * x * x, fpmax * (0.5 + (L - b) / (b - 1.0))))


class MujocoMuscle(Gait3dMuscle):
    """
    MuJoCo's rigid-tendon muscle with a polynomial path (see the module docstring).

    Parameters
    ----------
    muscle_dicts : list of dict
        One dict per muscle: ``name`` and ``parameters`` with ``fmax``, ``lengthrange`` ``(lr0, lr1)``, optionally
        ``range``, ``lmin``, ``lmax``, ``vmax``, ``fpmax``, ``fvmax``, ``tact``, ``tdeact`` (MuJoCo's defaults otherwise), ``fasttwitch`` (fast-twitch fibre fraction, for the metabolic cost),
        and ``_fitted_path``: ``L0`` (length with the crossed coordinates at zero), ``coords``, ``q0``, ``exponents``,
        ``coeffs`` and ``ranges`` (coordinate name to the fitted ``[lower, upper]``).
    joint_names : list of str
        The model's degrees of freedom, in coordinate order.
    """

    requires_fitted_path = False
    fast_torque_jacobian = False
    # MuJoCo's activation dynamics with an excitation state; set from the model yaml (actuator_parser.configure_from_cfg)
    activation_dynamics = True

    def __init__(self, muscle_dicts, joint_names) -> None:
        # Millard2012 builds the grouped path polynomials (and a state layout that is replaced below); Gait3dMuscle's
        # constructor reads a data file this class does not use.
        Millard2012.__init__(self, muscle_dicts, joint_names)

        def column(key):
            values = []
            for m in muscle_dicts:
                p = m["parameters"]
                values.append(float(p[key]) if key in p else float(DEFAULTS[key]))
            return jnp.asarray(values)[:, jnp.newaxis]

        lr = np.array([m["parameters"]["lengthrange"] for m in muscle_dicts], dtype=float)
        rng = np.array([m["parameters"].get("range", DEFAULTS["range"]) for m in muscle_dicts], dtype=float)
        lopt = (lr[:, 1] - lr[:, 0]) / (rng[:, 1] - rng[:, 0])
        if np.any(lopt <= 0):
            raise ValueError("MujocoMuscle: every muscle needs lengthrange[1] > lengthrange[0] and range[1] > range[0].")
        self.muscle_constants = {
            "fmax": jnp.asarray([float(m["parameters"]["fmax"]) for m in muscle_dicts])[:, jnp.newaxis],
            "lceopt": jnp.asarray(lopt)[:, jnp.newaxis],
            "lr0": jnp.asarray(lr[:, 0])[:, jnp.newaxis],
            "r0": jnp.asarray(rng[:, 0])[:, jnp.newaxis],
            "lmin": column("lmin"), "lmax": column("lmax"), "vmax": column("vmax"),
            "fpmax": column("fpmax"), "fvmax": column("fvmax"),
            "Tact": column("tact"), "Tdeact": column("tdeact"),
        }
        # Bhargava force-length width: Gaussian with the half-maximum half-width of MuJoCo's FL, (lmax - lmin) / 4
        half_width = 0.25 * (self.muscle_constants["lmax"] - self.muscle_constants["lmin"])
        self.muscle_constants["gamma"] = half_width ** 2 / np.log(2.0)
        self.muscle_constants["alpha0"] = jnp.zeros_like(half_width)
        warnings.warn("MujocoMuscle has no force-length width gamma (needed by the metabolic cost of cot_term): it is set "
                      "to the Gaussian that matches the half-maximum width of MuJoCo's force-length curve, "
                      "gamma = ((lmax - lmin) / 4)^2 / ln 2.", stacklevel=2)
        smooth = column("tausmooth")
        self.muscle_constants["tausmooth"] = jnp.where(smooth > 0, smooth, DEFAULT_TAUSMOOTH)
        # fibre type for the metabolic cost, when every muscle gives ``fasttwitch`` (``cot_term`` reads it from here;
        # otherwise it looks the fractions up by the names of the gait3d muscles)
        if all("fasttwitch" in m["parameters"] for m in muscle_dicts):
            self.muscle_constants["fast_twitch_fraction"] = column("fasttwitch")
        # MuJoCo's passive force reads its own parameters (biasprm: range, force, lmax, fpmax); they equal the active
        # ones unless a muscle gives bias_range, bias_fmax, bias_lmax or bias_fpmax
        brng = np.array([m["parameters"].get("bias_range", rng[i]) for i, m in enumerate(muscle_dicts)], dtype=float)
        self.muscle_constants.update({
            "lceopt_bias": jnp.asarray((lr[:, 1] - lr[:, 0]) / (brng[:, 1] - brng[:, 0]))[:, jnp.newaxis],
            "r0_bias": jnp.asarray(brng[:, 0])[:, jnp.newaxis],
            "fmax_bias": jnp.asarray([float(m["parameters"].get("bias_fmax", m["parameters"]["fmax"]))
                                      for m in muscle_dicts])[:, jnp.newaxis],
            "lmax_bias": jnp.asarray([float(m["parameters"].get("bias_lmax", self.muscle_constants["lmax"][i, 0]))
                                      for i, m in enumerate(muscle_dicts)])[:, jnp.newaxis],
            "fpmax_bias": jnp.asarray([float(m["parameters"].get("bias_fpmax", self.muscle_constants["fpmax"][i, 0]))
                                       for i, m in enumerate(muscle_dicts)])[:, jnp.newaxis],
        })

        # fitted range of every crossed coordinate, for the linear continuation of the path outside it
        fits = [m["parameters"]["_fitted_path"] for m in muscle_dicts]
        for grp in self._path_groups:
            lo = np.full(grp["coord_index"].shape, -1e3)
            hi = np.full(grp["coord_index"].shape, 1e3)
            active = np.asarray(grp["coord_active"])[..., 0]
            for g, mi in enumerate(np.asarray(grp["muscles"])):
                for j, name in enumerate(fits[mi]["coords"]):
                    if active[g, j] > 0 and name in fits[mi].get("ranges", {}):
                        lo[g, j], hi[g, j] = fits[mi]["ranges"][name]
            grp["lo"], grp["hi"] = jnp.asarray(lo)[..., jnp.newaxis], jnp.asarray(hi)[..., jnp.newaxis]

        n = self.n_actuators
        self.dynamics = bool(type(self).activation_dynamics)
        self.state_vector = [f"a_{name}" for name in self.names]
        self.idx = {"a": jnp.arange(n)}
        if self.dynamics:
            self.state_vector += [f"e_{name}" for name in self.names]
            self.idx["e"] = jnp.arange(n, 2 * n)
        self.bounds = {"states": {"min": jnp.zeros(len(self.state_vector)), "max": jnp.ones(len(self.state_vector))}}

    # ------------------------------------------------------------------ force
    def normalized_length_velocity(self, Lm, v):
        """
        Map muscle-tendon length and velocity onto MuJoCo's normalised length and velocity.

        Parameters
        ----------
        Lm, v : jax.Array
            Length [m] and lengthening velocity [m/s], shape ``(n_actuators, n_samples)``.

        Returns
        -------
            ``(L, V)``: ``L = r0 + (Lm - lr0) / L0`` and ``V = v / (L0 vmax)``.
        """
        mc = self.muscle_constants
        return mc["r0"] + (Lm - mc["lr0"]) / mc["lceopt"], v / (mc["lceopt"] * mc["vmax"])

    def _forces(self, states):
        """Active force, passive force [N] and moment arms ``(n_actuators, n_joints, n_samples)`` of a node or a batch."""
        if states.q.ndim < 2:
            q, qd = states.q[:, jnp.newaxis], states.qd[:, jnp.newaxis]
            a = states.actuator_model[self.idx["a"]][:, jnp.newaxis]
        else:
            q, qd = states.q.T, states.qd.T
            a = states.actuator_model[:, self.idx["a"]].T
        Lm, moment_arm = self._length_and_moment_arm(q)
        v = -jnp.einsum("ijs,js->is", moment_arm, qd)
        L, V = self.normalized_length_velocity(Lm, v)
        mc = self.muscle_constants
        active = mc["fmax"] * a * gain_length(L, mc["lmin"], mc["lmax"]) * gain_velocity(V, mc["fvmax"])
        L_bias = mc["r0_bias"] + (Lm - mc["lr0"]) / mc["lceopt_bias"]
        passive = mc["fmax_bias"] * bias_length(L_bias, mc["lmax_bias"], mc["fpmax_bias"])
        return active, passive, moment_arm

    def get_lce(self, states):
        """
        Fibre length and velocity of the rigid-tendon muscle, in the units of the Hill-type muscles' ``Lce`` states.

        Parameters
        ----------
        states : States
            One node or a batch; uses ``q`` and ``qd``.

        Returns
        -------
            ``(Lce, Lce_dot)``, shape ``(n_actuators, n_samples)``: the normalised length ``L`` (optimal lengths, 1 at
            ``L0``) and its rate ``v / L0`` [optimal lengths / s], positive when lengthening.
        """
        q, qd = (states.q[:, jnp.newaxis], states.qd[:, jnp.newaxis]) if states.q.ndim < 2 else (states.q.T, states.qd.T)
        Lm, moment_arm = self._length_and_moment_arm(q)
        v = -jnp.einsum("ijs,js->is", moment_arm, qd)
        L, V = self.normalized_length_velocity(Lm, v)
        return L, V * self.muscle_constants["vmax"]

    def forward(self, states, constants, model, states_prev=None, h=None):
        """
        Joint torques of the muscles.

        Parameters
        ----------
        states : States
            One node or a batch; uses ``q``, ``qd`` and the activations.
        constants, model, states_prev, h :
            Unused (the velocity comes from ``qd`` of the same node).

        Returns
        -------
            Torques ``(n_samples, n_joints)``, the layout of `Millard2012.forward`. Differentiated through the analytic
            rule of `_torque` (``fast_jacobian``), or by plain autodiff of `_forces` when that is switched off.
        """
        if not type(self).fast_jacobian:
            active, passive, moment_arm = self._forces(states)
            return jnp.einsum("ijt,it->tj", moment_arm, active + passive)
        if states.q.ndim < 2:
            return self._torque(states.q, states.qd, states.actuator_model[self.idx["a"]])[None, :]
        a = states.actuator_model[:, self.idx["a"]]
        return jax.vmap(self._torque)(states.q, states.qd, a)

    # ------------------------------------------------------------------ analytic Jacobian of the torque
    # Plain reverse-mode autodiff of the torque differentiates the path polynomials twice (the moment arm is their
    # derivative) once per output row, through all their terms. The rule below evaluates the polynomial's value, gradient
    # and Hessian once per call, in each muscle's few crossed coordinates, and the tangent is then a handful of small
    # products per muscle that are linear in the tangents, so reverse mode transposes it cheaply.
    fast_jacobian = True

    @staticmethod
    def _power_tables2(u, lo, hi, max_degree):
        """``q^p`` (p = 0..max_degree) with first and second derivatives, continued linearly outside ``[lo, hi]``."""
        values, d1, d2 = [jnp.ones_like(u), u], [jnp.zeros_like(u), jnp.ones_like(u)], [jnp.zeros_like(u)] * 2
        for p in range(2, max_degree + 1):
            inside = (u ** p, p * u ** (p - 1), p * (p - 1) * u ** (p - 2))
            below = (lo ** (p - 1) * (p * u - (p - 1) * lo), p * lo ** (p - 1) * jnp.ones_like(u), jnp.zeros_like(u))
            above = (hi ** (p - 1) * (p * u - (p - 1) * hi), p * hi ** (p - 1) * jnp.ones_like(u), jnp.zeros_like(u))
            pick = lambda i: jnp.where(u < lo, below[i], jnp.where(u < hi, inside[i], above[i]))
            values.append(pick(0))
            d1.append(pick(1))
            d2.append(pick(2))
        return jnp.stack(values, -1), jnp.stack(d1, -1), jnp.stack(d2, -1)

    def _path_group(self, grp, q):
        """
        Path polynomial of one group of muscles at one node: value, gradient and Hessian in its crossed coordinates.

        Returns
        -------
            ``(L, dL, H)`` of shapes ``(n_g,)``, ``(n_g, k)``, ``(n_g, k, k)``; inactive coordinate slots give zeros.
        """
        k = grp["n_crossed"]
        active = grp["coord_active"][..., 0]                                       # (n_g, k)
        u = q[grp["coord_index"]] * active
        vals, d1, d2 = self._power_tables2(u, grp["lo"][..., 0], grp["hi"][..., 0], max(grp["max_degree"], 2))
        e = grp["exponents"]                                                        # (n_g, T, k)
        take = lambda table: jnp.take_along_axis(table[:, None, :, :], e[..., None], axis=-1)[..., 0]   # (n_g, T, k)
        s0, s1, s2 = take(vals), take(d1), take(d2)
        c = grp["coeffs"]                                                           # (n_g, T)
        eye = jnp.eye(k, dtype=bool)
        others = jnp.where(eye[None, None], 1.0, s0[:, :, None, :]).prod(-1)       # prod over m != j: (n_g, T, k)
        L = jnp.einsum("gt,gt->g", c, s0.prod(-1))
        dL = jnp.einsum("gt,gtj->gj", c, s1 * others) * active
        pair = eye[:, None, :] | eye[None, :, :]                                    # [j, l, m]: m == j or m == l
        rest = jnp.where(pair[None, None], 1.0, s0[:, :, None, None, :]).prod(-1)  # prod over m != j, l: (n_g, T, k, k)
        cross = s1[:, :, :, None] * s1[:, :, None, :] * rest
        diag = s2 * others
        H = jnp.einsum("gt,gtjl->gjl", c, jnp.where(eye[None, None], diag[:, :, :, None], cross))
        H = H * active[:, :, None] * active[:, None, :]
        return L, dL, H

    def _muscle_curves(self, Lm, v):
        """Curve values and their slopes per muscle at length ``Lm`` and lengthening velocity ``v`` (both ``(n,)``)."""
        mc = {k: x[:, 0] for k, x in self.muscle_constants.items()}
        L = mc["r0"] + (Lm - mc["lr0"]) / mc["lceopt"]
        V = v / (mc["lceopt"] * mc["vmax"])
        Lb = mc["r0_bias"] + (Lm - mc["lr0"]) / mc["lceopt_bias"]
        one = jnp.ones_like(L)
        FL, dFL = jax.jvp(lambda x: gain_length(x, mc["lmin"], mc["lmax"]), (L,), (one,))
        FV, dFV = jax.jvp(lambda x: gain_velocity(x, mc["fvmax"]), (V,), (one,))
        FP, dFP = jax.jvp(lambda x: bias_length(x, mc["lmax_bias"], mc["fpmax_bias"]), (Lb,), (one,))
        return mc, FL, dFL, FV, dFV, FP, dFP

    def _torque_parts(self, q, qd, a):
        """Everything the torque and its tangent need, per path group, at one node."""
        n = self.n_actuators
        Lm = self.L0[:, 0]
        v = jnp.zeros(n, dtype=q.dtype)
        parts = []
        for grp in self._path_groups:
            L, dL, H = self._path_group(grp, q)
            idx = grp["muscles"]
            qd_c = qd[grp["coord_index"]] * grp["coord_active"][..., 0]
            Lm = Lm.at[idx].add(L)
            v = v.at[idx].add(jnp.einsum("gj,gj->g", dL, qd_c))
            parts.append((grp, idx, dL, H, qd_c))
        mc, FL, dFL, FV, dFV, FP, dFP = self._muscle_curves(Lm, v)
        F = mc["fmax"] * a * FL * FV + mc["fmax_bias"] * FP
        return parts, mc, F, FL, dFL, FV, dFV, dFP

    def _torque_value(self, q, qd, a):
        """Joint torques ``(n_joints,)`` of one node: ``tau_j = sum_i r_ij F_i`` with ``r = -dL/dq``."""
        parts, _, F, *_ = self._torque_parts(q, qd, a)
        tau = jnp.zeros(self._n_joints, dtype=q.dtype)
        for grp, idx, dL, _, _ in parts:
            tau = tau.at[grp["coord_index"]].add(-dL * F[idx][:, None])
        return tau

    def _torque_tangent(self, primals, tangents):
        """Torque and its analytic tangent (see the comment above `fast_jacobian`)."""
        q, qd, a = primals
        dq, dqd, da = tangents
        parts, mc, F, FL, dFL, FV, dFV, dFP = self._torque_parts(q, qd, a)
        # dF = dF/da da + dF/dL dL + dF/dv dv, with dL = sum_j dL_j dq_j and dv = sum_jl H_jl dq_l qd_j + dL_j dqd_j
        dF_da = mc["fmax"] * FL * FV
        dF_dL = mc["fmax"] * a * dFL * FV / mc["lceopt"] + mc["fmax_bias"] * dFP / mc["lceopt_bias"]
        dF_dv = mc["fmax"] * a * FL * dFV / (mc["lceopt"] * mc["vmax"])
        dLm = jnp.zeros(self.n_actuators, dtype=q.dtype)
        dv = jnp.zeros(self.n_actuators, dtype=q.dtype)
        dgrad = []
        for grp, idx, dL, H, qd_c in parts:
            active = grp["coord_active"][..., 0]
            dq_c = dq[grp["coord_index"]] * active
            dqd_c = dqd[grp["coord_index"]] * active
            Hdq = jnp.einsum("gjl,gl->gj", H, dq_c)                                # change of the length gradient
            dLm = dLm.at[idx].add(jnp.einsum("gj,gj->g", dL, dq_c))
            dv = dv.at[idx].add(jnp.einsum("gj,gj->g", Hdq, qd_c) + jnp.einsum("gj,gj->g", dL, dqd_c))
            dgrad.append(Hdq)
        dF = dF_da * da + dF_dL * dLm + dF_dv * dv
        tau = jnp.zeros(self._n_joints, dtype=q.dtype)
        dtau = jnp.zeros(self._n_joints, dtype=q.dtype)
        for (grp, idx, dL, _, _), Hdq in zip(parts, dgrad):
            tau = tau.at[grp["coord_index"]].add(-dL * F[idx][:, None])
            dtau = dtau.at[grp["coord_index"]].add(-dL * dF[idx][:, None] - Hdq * F[idx][:, None])
        return tau, dtau

    def _torque(self, q, qd, a):
        """`_torque_value` with the analytic tangent rule `_torque_tangent` (a ``jax.custom_jvp``, built once)."""
        fn = self.__dict__.get("_torque_fn")
        if fn is None:
            fn = jax.custom_jvp(self._torque_value)
            fn.defjvp(self._torque_tangent)
            self.__dict__["_torque_fn"] = fn
        return fn(q, qd, a)

    def __getstate__(self):
        # the custom_jvp wrapper is rebuilt on first use; it is not pickled with the (cached) model
        state = self.__dict__.copy()
        state.pop("_torque_fn", None)
        return state

    def muscle_equations(self, states, L_ce_dot=None, constants=None, model=None, return_moment_arm=False):
        """
        Forces in the layout of the Hill-type muscles, for plots and summaries.

        Returns
        -------
            ``(F_active, F_total, F_passive)`` in newtons, shape ``(n_actuators, n_samples)``, and the moment arms when
            ``return_moment_arm``. With a rigid tendon the tendon force is the total force.
        """
        active, passive, moment_arm = self._forces(states)
        out = (active, active + passive, passive)
        return (*out, moment_arm) if return_moment_arm else out

    # ------------------------------------------------------------------ activation dynamics
    def _rate(self, a, e):
        """``da/dt`` of every muscle; ``a``, ``e`` shape ``(..., n_actuators)``."""
        mc = self.muscle_constants
        return activation_rate(a, e, mc["Tact"][:, 0], mc["Tdeact"][:, 0], mc["tausmooth"][:, 0])

    def _residual(self, a_curr, e_curr, a_prev, h):
        """Backward Euler step of the activation dynamics: ``a - a_prev - h da/dt(a, e)``."""
        return a_curr - a_prev - h * self._rate(a_curr, e_curr)

    def _n_rows(self, model, settings):
        """Rows of the activation constraint: one per muscle and interval (plus the periodic wrap), or the e = a pin."""
        nnodes = settings.get("nnodes")
        if nnodes == 1:
            return 1
        return nnodes - 1 + (1 if self._periodic_actuator_mirror(model, settings) is not None else 0)

    def get_n_constraints(self, model=None, settings=None):
        if not self.dynamics:
            return 0
        return self.n_actuators * self._n_rows(model, settings)

    def get_n_constraints_per_node(self):
        return 0

    def get_nnz(self, model=None, settings=None):
        if not self.dynamics:
            return 0
        if settings.get("nnodes") == 1:
            return 2 * self.n_actuators                     # e - a: one entry for e, one for a
        return 4 * self.n_actuators * self._n_rows(model, settings)   # a, e, a_prev, dur

    @staticmethod
    def _check_fixed_h(settings):
        if settings.get("discretization", {}).get("args", {}).get("adaptive_h", False):
            raise NotImplementedError("MujocoMuscle activation dynamics do not support adaptive_h.")

    def _block(self, states, i, mirror=None):
        """Activations (optionally through the mirror permutation) and excitations of node ``i``."""
        block = states.actuator_model[i]
        if mirror is not None:
            return block[mirror[self.idx["a"]]], block[mirror[self.idx["e"]]]
        return block[self.idx["a"]], block[self.idx["e"]]

    def constraints(self, states, constants, model, settings):
        """Residuals: ``(nnodes - 1) x n`` interval steps (interval-major), then the wrap ``n`` (periodic), or ``e - a``."""
        if not self.dynamics:
            return jnp.zeros(0)
        states_dict, globals_dict = states
        inner = states_dict.states if hasattr(states_dict, "states") else states_dict
        nnodes = settings.get("nnodes")
        if nnodes == 1:
            a0, e0 = self._block(inner, 0)
            return e0 - a0
        self._check_fixed_h(settings)
        from biosym.constraints.dynamics import _node_h

        h = _node_h(globals_dict, settings, nnodes - 1)[:, None]
        act = inner.actuator_model
        a, e = act[:nnodes, self.idx["a"]], act[:nnodes, self.idx["e"]]
        rows = [self._residual(a[1:], e[1:], a[:-1], h).reshape(-1)]
        mirror = self._periodic_actuator_mirror(model, settings)
        if mirror is not None:
            h_wrap = _node_h(globals_dict, settings, nnodes)[-1]
            a_last, _ = self._block(inner, nnodes - 1, mirror)
            rows.append(self._residual(a[0], e[0], a_last, h_wrap))
        return jnp.concatenate(rows)

    def _actuator_columns(self, node):
        """Column of every actuator state within one node's decision vector (``States.to_array`` order)."""
        offset = 0
        for name in node.names:
            value = getattr(node, name)
            if value is None:
                continue
            if name == "actuator_model":
                return offset + getattr(self, "_state_start", 0)
            offset += value.shape[-1]
        raise ValueError("MujocoMuscle: the decision states have no actuator_model block.")

    def jacobian(self, states, constants, model, settings):
        """Sparse Jacobian of `constraints`: per row the columns ``a[i]``, ``e[i]``, ``a[i-1]`` and ``dur``."""
        empty = jnp.zeros(0, dtype=int)
        if not self.dynamics:
            return empty, empty, jnp.zeros(0)
        states_dict, globals_dict = states
        inner = states_dict.states if hasattr(states_dict, "states") else states_dict
        nnodes = settings.get("nnodes")
        n = self.n_actuators
        nvpn = states_dict.get_n_states()
        start = self._actuator_columns(states_dict[0])
        col_a = start + np.asarray(self.idx["a"])
        col_e = start + np.asarray(self.idx["e"])
        muscles = np.arange(n)
        if nnodes == 1:
            rows = np.concatenate([muscles, muscles])
            cols = np.concatenate([col_e, col_a])
            return jnp.asarray(rows), jnp.asarray(cols), jnp.concatenate([jnp.ones(n), -jnp.ones(n)])
        self._check_fixed_h(settings)
        from biosym.constraints.dynamics import _node_h

        nnodes_dur = settings.get("nnodes_dur", nnodes)
        h_col = nnodes_dur * nvpn
        h_scale = 1.0 / (nnodes_dur - 1)
        act = inner.actuator_model
        a, e = act[:nnodes, self.idx["a"]], act[:nnodes, self.idx["e"]]

        # rate and its partial derivatives; the rate is elementwise in the muscles, so the gradient of its sum over the
        # muscles is the vector of partials
        grad = jax.vmap(jax.grad(lambda x, y: jnp.sum(self._rate(x, y)), argnums=(0, 1)))

        h = _node_h(globals_dict, settings, nnodes - 1)[:, None]
        d_a, d_e = grad(a[1:], e[1:])
        rate = self._rate(a[1:], e[1:])
        node = np.arange(1, nnodes)[:, None]
        row = (node - 1) * n + muscles[None, :]
        rows = [row, row, row, row]
        cols = [node * nvpn + col_a[None, :], node * nvpn + col_e[None, :], (node - 1) * nvpn + col_a[None, :],
                np.full(row.shape, h_col)]
        data = [1.0 - h * d_a, -h * d_e, -jnp.ones_like(d_a), -rate * h_scale]

        mirror = self._periodic_actuator_mirror(model, settings)
        if mirror is not None:
            h_wrap = _node_h(globals_dict, settings, nnodes)[-1]
            da0, de0 = grad(a[:1], e[:1])
            r0 = self._rate(a[0], e[0])
            wrap_row = (nnodes - 1) * n + muscles
            # the wrap's predecessor is the last node's activation of the mirrored muscle
            prev_cols = (nnodes - 1) * nvpn + start + mirror[self.idx["a"]]      # jnp: traced inside the jitted Jacobian
            rows += [wrap_row] * 4
            cols += [col_a, col_e, prev_cols, np.full(n, h_col)]
            data += [1.0 - h_wrap * da0[0], -h_wrap * de0[0], -jnp.ones(n), -r0 * h_scale]
        rows = jnp.concatenate([jnp.ravel(jnp.asarray(r)) for r in rows])
        cols = jnp.concatenate([jnp.ravel(jnp.asarray(c)) for c in cols])
        data = jnp.concatenate([jnp.ravel(d) for d in data])
        return rows, cols, data
