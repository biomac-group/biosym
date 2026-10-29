import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives.base_objective import BaseObjective


class Objective(BaseObjective):
    """
    Objective term for minimizing torques.
    """

    def __init__(self, model, settings, **kwargs):
        """
        Initialize the BaseObjective class with a model and settings.
        :param model: biosym model object representing the system to be controlled.
        :param settings: Dictionary containing settings for the objective function.
        :param weighting: how the actuators are weighted in the mean over
            actuators (weights always normalized to sum to 1, matching
            BioMAC-Sim-Toolbox's effortTermMuscles.m):

            "volumeweighted" (default for muscle models)
                each muscle by fmax * lceopt, a proxy for muscle volume/mass
                (mass ~ (fmax/sigma) * rho * lceopt). Muscle models only.
            "equal" (default for torque models)
                every actuator 1/n_actuators. A tiny actuator then costs as
                much per unit of control as a large one.
            "strength"
                each actuator by its strength: optimal_force for
                CoordinateActuator, fmax for muscles, max(|min|, |max|) for
                actuators whose control is the torque itself
                (TorqueActuator). The torque-model analogue of
                "volumeweighted": strength ~ PCSA * moment arm and volume ~
                PCSA * fibre length, so strength is a volume proxy when the
                fibre-length / moment-arm ratio is similar across joints.
                Weak actuators become cheap per unit of control, as small
                muscles are. Exclude actuators whose strength is a modelling
                placeholder (see `exclude`), or they dominate the weights.
            "custom"
                weights given in `weights`, e.g. muscle volumes summed over
                the muscles crossing each joint.
        :param weights: for weighting="custom": {actuator_name: weight} or a
            list in actuator order. Names not listed get `default_weight`
            (an error if that is not given). Normalized to sum to 1.
        :param default_weight: weight for actuators not listed in `weights`.
        :param exclude: actuator names (or the coordinates they drive) given
            weight 0 before normalization, e.g. actuators of pinned joints or
            placeholder trunk actuators. Their controls are then free in this
            term (still bounded).
        :param normalize: bool, default False (opt-in). When True the term is
            reported as a generalized mean of the controls instead of a mean
            of their powers:

                J = ( sum_k sum_a w_a |u_a,k|^p / n ) ^ (1/p) / u_ref

            i.e. the "effective fraction of strength" the actuators work at.
            This keeps the value of order |u| whatever the exponent p (raw
            |u|^p is 1e-4..1e-6 for |u| ~ 0.01..0.05 and p = 3), so it is
            O(0.01..1) without an obj_scaling_factor, and changing p no longer
            changes the magnitude of the objective by orders. For an effort-only
            objective the optimum is identical (x -> x^(1/p) is monotonic); in a
            multi-term objective the weights act on this normalized value.
        :param u_ref: float, default 1.0. Reference control level dividing the
            normalized value (only used with normalize). With 1.0, J is the
            effective fraction of strength itself.
        :param eps: float, default 1e-8. Added inside the root so its gradient
            stays finite when every control is exactly zero (e.g. a zero initial
            guess). Only used with normalize.
        """
        self.model = model
        self.settings = settings

        if "exponent" in kwargs:
            self.exponent = kwargs["exponent"]
        else:
            self.exponent = 2

        self.speedweighting = kwargs.get("speedweighting", False)

        # Opt-in normalization (see docstring). Off by default
        self.normalize = bool(kwargs.get("normalize", False))
        self.u_ref = float(kwargs.get("u_ref", 1.0))
        self.eps = float(kwargs.get("eps", 1e-8))
        if self.u_ref <= 0:
            raise ValueError("effort_term: u_ref must be positive.")

        self._columns = None
        self._scale = None
        if hasattr(self.model.actuators, "_member_slices"):
            self._init_multi(kwargs)
            return

        n_actuators = self.model.actuators.get_n_actuators()
        self.n_actuators = n_actuators
        muscle_constants = getattr(self.model.actuators, "muscle_constants", None)
        has_muscle_volume = (
            muscle_constants is not None and "fmax" in muscle_constants and "lceopt" in muscle_constants
        )
        weighting = kwargs.get("weighting", "volumeweighted" if has_muscle_volume else "equal")
        names = _actuator_names(self.model.actuators, n_actuators)
        self.actuator_names = names

        if weighting == "volumeweighted":
            if not has_muscle_volume:
                raise ValueError(
                    "weighting='volumeweighted' requires a muscle actuator model exposing "
                    "'fmax' and 'lceopt' (e.g. Hill2d); this model's actuators don't have those. "
                    "For torque actuators use weighting='strength' or 'custom'."
                )
            # Muscle "volume" proxy: mass ~ (fmax / sigma) * rho * lceopt, sigma/rho constant
            # across muscles, so fmax * lceopt is proportional to muscle volume/mass.
            raw = np.asarray(muscle_constants["fmax"], float).flatten() * \
                np.asarray(muscle_constants["lceopt"], float).flatten()
        elif weighting == "equal":
            raw = np.ones(n_actuators)
        elif weighting == "strength":
            raw = _actuator_strengths(self.model.actuators, n_actuators)
        elif weighting == "custom":
            raw = _custom_weights(kwargs.get("weights"), names, kwargs.get("default_weight"))
        else:
            raise ValueError(f"Unknown weighting '{weighting}'. Valid options: "
                             "'volumeweighted', 'equal', 'strength', 'custom'.")

        raw = np.asarray(raw, float).copy()
        if raw.shape != (n_actuators,):
            raise ValueError(f"effort_term: {raw.size} weights for {n_actuators} actuators.")
        excluded = _match_actuators(kwargs.get("exclude") or [], self.model.actuators, names)
        raw[excluded] = 0.0
        if np.any(raw < 0) or not np.isfinite(raw).all():
            raise ValueError("effort_term: weights must be finite and non-negative.")
        if raw.sum() <= 0:
            raise ValueError("effort_term: all actuator weights are zero (check exclude/weights).")
        self.weighting = weighting
        self.weights = jnp.asarray(raw / raw.sum())

    def _init_multi(self, kwargs):
        """Columns and weights for a model with several actuator groups.

        A MultiActuator has no ``idx`` of its own, so the penalised columns and
        weights are assembled per member: the activation slots of Hill-type
        muscles, and the whole state block of torque-like members (one value per
        actuator). ``select`` picks "muscles", "torques" or "all" (default).
        """
        acts = self.model.actuators
        select = kwargs.get("select", "all")
        if select not in ("all", "muscles", "torques"):
            raise ValueError("effort_term: select must be 'all', 'muscles' or 'torques'.")
        weighting = kwargs.get("weighting", "volumeweighted" if select == "muscles" else "equal")
        cols, names, volume, strength, scale = [], [], [], [], []
        defs = {}
        for member, s0, _, _, _ in acts._member_slices():
            mc = getattr(member, "muscle_constants", None)
            is_muscle = mc is not None and "fmax" in mc and hasattr(member, "idx") and "a" in member.idx
            if (select == "muscles" and not is_muscle) or (select == "torques" and is_muscle):
                continue
            if is_muscle:
                cols += list(s0 + np.asarray(member.idx["a"], int))
                names += list(member.names)
                defs.update({n: {} for n in member.names})
                fmax = np.asarray(mc["fmax"], float).ravel()
                volume += list(fmax * np.asarray(mc["lceopt"], float).ravel())
                strength += list(fmax)
                scale += [1.0] * len(fmax)
            else:
                n = member.get_n_actuators()
                cols += list(s0 + np.arange(n))
                names += list(member.actuators.keys())
                defs.update(member.actuators)
                volume += [np.nan] * n
                member_strength = list(_actuator_strengths(member, n))
                strength += member_strength
                # The state of a coordinate actuator is its generalised force; the
                # BioMAC toolbox penalises the normalised control (force / gear
                # ratio). Divide by the gear ratio unless gear_normalized is false.
                gear = kwargs.get("gear")
                if gear is not None:
                    # Explicit gear ratio (scalar, or {actuator: ratio}). Needed when the
                    # model file has folded the gear into the control bounds, so the
                    # actuator's own optimal_force reads 1.
                    names_here = list(member.actuators.keys())
                    scale += [float(gear[a]) if isinstance(gear, dict) else float(gear) for a in names_here]
                else:
                    scale += member_strength if kwargs.get("gear_normalized", True) else [1.0] * n
        if not cols:
            raise ValueError(f"effort_term: no actuators selected by select='{select}'.")
        if weighting == "volumeweighted":
            if np.isnan(volume).any():
                raise ValueError("weighting='volumeweighted' needs muscles only; use select='muscles'.")
            raw = np.array(volume)
        elif weighting == "equal":
            raw = np.ones(len(cols))
        elif weighting == "strength":
            raw = np.array(strength)
        elif weighting == "custom":
            raw = _custom_weights(kwargs.get("weights"), names, kwargs.get("default_weight"))
        else:
            raise ValueError(f"Unknown weighting '{weighting}'.")
        raw = np.asarray(raw, float).copy()
        view = type("_Defs", (), {"actuators": defs})()
        raw[_match_actuators(kwargs.get("exclude") or [], view, names)] = 0.0
        if np.any(raw < 0) or not np.isfinite(raw).all() or raw.sum() <= 0:
            raise ValueError("effort_term: weights must be finite, non-negative and not all zero.")
        self._columns = jnp.asarray(np.array(cols, int))
        self._scale = jnp.asarray(np.array(scale, float))
        self.n_actuators = len(cols)
        self.actuator_names = names
        self.weighting = weighting
        self.weights = jnp.asarray(raw / raw.sum())

    def _get_info(self):
        """
        Get information about the objective function.
        This method can be overridden in subclasses to provide specific information.
        """
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Objective term for minimizing effort.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "idx_int_forces": self.model.tau.combined_idx,
            "n_int_forces": self.model.tau.n,
            # Hill2d/Millard2012 expose an "a" (activation) slot per actuator
            # within a larger per-actuator state block (Lce, a, e, ... --
            # Hill2d's Lce_dot is derived, not a state, see hill2d.py);
            # CoordinateActuator/TorqueActuator have no such split -- their
            # entire actuator_model state block *is* one value per actuator
            # (the commanded generalized force itself), so every slot is the
            # quantity to penalize.
            "range_actuators": (
                self._columns if self._columns is not None
                else self.model.actuators.idx["a"] if hasattr(self.model.actuators, "idx")
                else jnp.arange(self.n_actuators)
            ),
            "exponent": self.exponent,
            "speedweighting": self.speedweighting,
            "weights": self.weights,
            "scale": self._scale if self._scale is not None else 1.0,
            "normalize": self.normalize,
            "u_ref": self.u_ref,
            "eps": self.eps,
        }

    def get_objfun(self):
        """:return: The objective function."""
        fun = partial(objfun, settings=self.settings, info=self._get_info())
        return jax.jit(fun)

    def get_gradient(self):
        """:return: The gradient of the objective function."""
        fun = partial(objfun, settings=self.settings, info=self._get_info())
        return jax.jit(jax.grad(fun, argnums=[0, 1]))


def objfun(states_list, globals_dict, settings, info):
    """
    Evaluate the objective function.

    :param model: biosym model object.
    :param states_list: Dictionary containing the current states.
    :param settings: Settings for the objective function.
    :param info: Information about the objective function.
    :return: The evaluated value of the objective function.
    """
    # Per-node average control cost (no `dur` folded in here -- unlike a
    # stray `* dur` before the exponent, which would spuriously raise dur to
    # the exponent power in the total cost and reward shrinking it). The
    # nnodes normalization must happen *after* the sum/power, not before --
    # dividing forces by nnodes first would raise nnodes to `exponent`'s
    # power too, the exact bug this comment warns against for dur.
    forces = states_list.actuator_model[: settings["nnodes"], info["range_actuators"]] / info["scale"]
    # info["weights"] sums to 1 over actuators (volume-weighted or equal, see Objective.__init__),
    # matching BioMAC-Sim-Toolbox's effortTermMuscles.m: sum(weights' * X.^exponent) / nNodes.
    output = jnp.sum(jnp.abs(jnp.power(forces, info["exponent"])) * info["weights"][None, :]) / settings["nnodes"]

    if globals_dict is not None and info["speedweighting"]:
        # Normalize the already-summed cost by speed^exponent (not per-node).
        output = output / jnp.power(globals_dict.speed, info["exponent"])

    if info["normalize"]:
        # Generalized (power) mean: back to the units of u, then relative to
        # u_ref. eps keeps d/dx x^(1/p) finite at x = 0. Python-level branch on
        # a static flag, so the un-normalized graph is unchanged.
        output = jnp.power(output + info["eps"], 1.0 / info["exponent"]) / info["u_ref"]

    return output


# ----------------------------------------------------------------------
# Weighting helpers (run once at construction, plain numpy)
# ----------------------------------------------------------------------
def _actuator_names(acts, n):
    try:
        names = list(acts.actuators.keys())
        if len(names) == n:
            return names
    except Exception:
        pass
    return [f"actuator_{i}" for i in range(n)]


def _actuator_strengths(acts, n):
    """Per-actuator strength: optimal_force, else fmax, else max(|min|, |max|)
    of the control bounds (for actuators whose control is the torque)."""
    of = getattr(acts, "optimal_force", None)
    if of is not None:
        s = np.abs(np.asarray(of, float).ravel())
        if s.size == n:
            return s
    mc = getattr(acts, "muscle_constants", None)
    if mc is not None and "fmax" in mc:
        s = np.abs(np.asarray(mc["fmax"], float).ravel())
        if s.size == n:
            return s
    try:
        b = acts.bounds["states"]
        s = np.maximum(np.abs(np.asarray(b["min"], float).ravel()),
                       np.abs(np.asarray(b["max"], float).ravel()))
        if s.size == n:
            return s
    except Exception:
        pass
    raise ValueError("weighting='strength': the actuator model exposes no optimal_force, "
                     "fmax or control bounds; use weighting='custom'.")


def _custom_weights(weights, names, default):
    if weights is None:
        raise ValueError("weighting='custom' needs `weights` ({actuator: weight} or a list).")
    if isinstance(weights, dict):
        unknown = [k for k in weights if k not in names]
        if unknown:
            raise ValueError(f"effort_term weights: unknown actuators {unknown}. Available: {names}")
        missing = [n for n in names if n not in weights]
        if missing and default is None:
            raise ValueError(f"effort_term weights: no weight for {missing}; list them or "
                             "give default_weight.")
        return np.array([float(weights.get(n, default if default is not None else 0.0))
                         for n in names])
    w = np.asarray(weights, float).ravel()
    if w.size != len(names):
        raise ValueError(f"effort_term weights: {w.size} values for {len(names)} actuators.")
    return w


def _match_actuators(items, acts, names):
    """Indices of actuators named in `items`, by actuator name or by the
    coordinate/joint it drives."""
    defs = getattr(acts, "actuators", {}) or {}
    idx = []
    for want in items:
        hits = [i for i, n in enumerate(names)
                if want == n or want in (str((defs.get(n) or {}).get("coordinate", "")),
                                         str((defs.get(n) or {}).get("joint", "")))]
        if not hits:
            raise ValueError(f"effort_term exclude: '{want}' matches no actuator or coordinate. "
                             f"Actuators: {names}")
        idx += hits
    return sorted(set(idx))