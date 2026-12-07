import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives.base_objective import BaseObjective


class Objective(BaseObjective):
    """
    Objective term penalising coordinates sitting close to their limits.

    A joint range is a hard box bound: free everywhere inside, infeasible
    outside. Nothing makes the interior preferable, so a coordinate that no
    other term constrains drifts to a limit and stays there, and which limit
    it picks depends on how the range happens to be written in the model file
    rather than on anything mechanical.

    The claim here is that a model does not hold joints against their
    anatomical stops, because a joint at its stop has no margin left to move
    in one direction. This is about the joint itself, not about what the limb
    as a whole can do, so it is deliberately separate from the manipulability
    term: a redundant limb can keep its foot fully mobile with one joint
    jammed, and that configuration should still cost something.

    The penalty is one-sided and local. It is exactly zero while a coordinate
    stays further than `band` from either limit, so a joint working in the
    middle of its range is unaffected, and it rises to 1 at the limit itself.
    Distance is measured as a fraction of the coordinate's own range, so
    rotational and translational coordinates are treated alike and no length
    or angle scale enters.

    Parameters
    ----------
    band : float, optional
        Width of the penalised zone at each end, as a fraction of the
        coordinate's full range. Default 0.1.
    beta : float, optional
        Sharpness of the smoothed hinge, in units of 1/band. Default 20. A
        plain max(0, .) has a kink at the band edge that degrades IPOPT's
        line search.
    coordinates : list of str, optional
        Coordinate names to penalise. Defaults to every coordinate with a
        finite range.
    exclude : list of str, optional
        Coordinate names to leave out, with or without the ``q_`` prefix.
        Useful for the floating-base coordinates, whose bounds are numerical
        rather than anatomical.
    """

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings

        self.band = float(kwargs.get("band", 0.1))
        self.beta = float(kwargs.get("beta", 20.0))
        self.eps_mid = float(kwargs.get("eps_mid", 0.01))
        if not 0.0 < self.band <= 0.5:
            raise ValueError(
                f"joint_limit_term: band must be in (0, 0.5]; got {self.band}. "
                "Both ends are penalised, so a band above 0.5 would leave no "
                "unpenalised interior."
            )

        names = list(model.coordinates.names)
        v = model.variables
        rows = v[(v.type == "state") & (v.name.isin(names))]
        lo = {r["name"]: float(r["xmin"]) for _, r in rows.iterrows()}
        hi = {r["name"]: float(r["xmax"]) for _, r in rows.iterrows()}

        exclude = {c if c.startswith("q_") else f"q_{c}"
                   for c in kwargs.get("exclude", [])}
        wanted = kwargs.get("coordinates")
        if wanted:
            wanted = [c if c.startswith("q_") else f"q_{c}" for c in wanted]
            missing = [c for c in wanted if c not in names]
            if missing:
                raise ValueError(
                    f"joint_limit_term: unknown coordinates {missing}. "
                    f"Available: {names}"
                )
        else:
            wanted = names

        cols, mins, spans = [], [], []
        for c in wanted:
            if c in exclude:
                continue
            span = hi[c] - lo[c]
            # An unbounded or degenerate coordinate has no meaningful "close to
            # its limit", so it contributes nothing rather than a huge or
            # infinite normalised distance.
            if not np.isfinite(span) or span <= 0:
                continue
            cols.append(names.index(c))
            mins.append(lo[c])
            spans.append(span)

        if not cols:
            raise ValueError(
                "joint_limit_term: no coordinate has a finite range to penalise."
            )

        self.coordinates = [names[i] for i in cols]
        self.cols = jnp.array(cols, dtype=jnp.int32)
        self.q_min = jnp.array(mins, dtype=float)
        self.q_span = jnp.array(spans, dtype=float)

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Penalises coordinates close to their range limits.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "cols": self.cols,
            "q_min": self.q_min,
            "q_span": self.q_span,
            "band": self.band,
            "beta": self.beta,
            "eps_mid": self.eps_mid,
            "n_coordinates": len(self.coordinates),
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

    :param states_list: States for every node.
    :param globals_dict: Global variables (unused: the penalty is a function of
        pose alone).
    :param settings: Settings for the objective function.
    :param info: Information about the objective function.
    :return: The evaluated value of the objective function.
    """
    s = states_list.states if hasattr(states_list, "states") else states_list
    q = jnp.asarray(s.q)
    if q.ndim == 1:
        q = q[None, :]
    q = q[: settings["nnodes"], info["cols"]]

    # Position within the range, 0 at the lower limit and 1 at the upper, so
    # the distance below is a pure fraction and both ends are symmetric.
    u = (q - info["q_min"][None, :]) / info["q_span"][None, :]
    # min(u, 1-u) is 0.5 - |u - 0.5|, so the only kink lives in the absolute
    # value, at mid-range. sqrt(x^2 + eps^2) rounds it off: the gradient passes
    # smoothly through zero there instead of reversing sign. At band 0.5 the
    # term's attractor sits on that corner, so smoothing it matters more than
    # it does at band 0.1. The value reads low by eps at mid-range and by far
    # less anywhere else.
    e = info["eps_mid"]
    d = 0.5 - jnp.sqrt(jnp.square(u - 0.5) + e * e)   # fraction to nearest limit

    # How far into the penalised band the coordinate has come: 0 at the band
    # edge, 1 at the limit, negative (and hinged away) anywhere further in.
    depth = 1.0 - d / info["band"]

    # Smoothed hinge, same construction as contact_share_term: jnp.logaddexp
    # stays stable for large positive beta*depth where log(1 + exp(.)) would
    # overflow.
    hinge = jnp.logaddexp(0.0, info["beta"] * depth) / info["beta"]

    # Squared and averaged, so the term runs 0 (every coordinate clear of its
    # band) to 1 (every coordinate hard against a limit).
    return jnp.sum(jnp.square(hinge)) / (info["n_coordinates"] * settings["nnodes"])