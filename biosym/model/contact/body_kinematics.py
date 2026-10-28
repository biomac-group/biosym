"""
Numeric forward kinematics of every body, in pure JAX.

Why this exists
---------------
Here the chain is walked numerically: one pass over the bodies gives
each body's rotation and origin. A contact point is then its body's origin
plus the body rotation times a fixed local offset, for all contacts at once
with array operations. The size of the compiled code depends on the number of
bodies, not on the number of contacts.

Conventions (identical to BiosymModel._create_sympy_model)
----------------------------------------------------------
- A body's origin sits at its parent's origin plus `offset` (the body's
  entry in constants.offset), expressed in the PARENT frame, plus
  axis * q for every slide joint of the body (axis in the parent frame,
  not normalised, as in model.py).
- The hinges of a body are applied in the order they are listed, each about
  its axis expressed in the frame produced by the previous hinge (SymPy
  orient(..., "Axis", (q, axis)), which normalises the axis).
- A body without hinges keeps its parent's orientation.
- Outputs are in model.rigid_bodies order, which is the order run["FK"]
  returns and the order every constraint indexing run["FK"] assumes.
"""

import jax.numpy as jnp
import numpy as np


def _skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


class BodyKinematics:
    """
    Parameters
    ----------
    model : biosym.model.model.BiosymModel
        Needs model.dicts["bodies"], model.coordinates.names,
        model.rigid_bodies, and the constants layout (g, mass, inertia, com,
        offset) used by constants.filter('model').to_array().

    Attributes
    ----------
    body_names : list of str
        Bodies in output order (model.rigid_bodies order).
    """

    def __init__(self, model):
        bodies = list(model.dicts["bodies"])
        names = [b["name"] for b in bodies]
        q_names = list(model.coordinates.names)

        # Where constants.offset starts inside the flat model-constants array
        # [g, mass, inertia, com, offset] (Constants.filter('model').to_array()).
        off0 = model.g.n + model.mass.n + model.inertia.n + model.com.n

        # Parent-first evaluation order (a body is evaluated after its parent).
        order, placed = [], set()
        while len(order) < len(bodies):
            progressed = False
            for i, b in enumerate(bodies):
                if i in placed:
                    continue
                if b["parent"] not in names or names.index(b["parent"]) in placed:
                    order.append(i)
                    placed.add(i)
                    progressed = True
            if not progressed:
                raise ValueError("BodyKinematics: the body tree contains a cycle.")
        slot = {i: k for k, i in enumerate(order)}

        # Static per-body description, all plain Python / NumPy so that it is
        # baked into the traced function as constants.
        self._spec = []
        for i in order:
            b = bodies[i]
            slides, hinges = [], []
            for j in b.get("joints", []):
                qi = q_names.index(f"q_{j['name']}")
                axis = np.asarray(j["axis"], dtype=float)
                if j["type"] == "slide":
                    slides.append((qi, axis))                       # not normalised (model.py)
                elif j["type"] == "hinge":
                    n = np.linalg.norm(axis)
                    if not np.isfinite(n) or n <= 0:
                        raise ValueError(f"Hinge '{j['name']}' has a zero axis.")
                    K = _skew(axis / n)
                    hinges.append((qi, K, K @ K))
            parent = slot[names.index(b["parent"])] if b["parent"] in names else -1
            self._spec.append({
                "parent": parent,
                "offset_idx": np.arange(off0 + 3 * i, off0 + 3 * i + 3),
                "slides": slides,
                "hinges": hinges,
            })

        self.body_names = list(model.rigid_bodies.keys())
        self._out = np.array([slot[names.index(n)] for n in self.body_names], dtype=np.int32)
        self.n_bodies = len(self.body_names)

    def index(self, body_name):
        """Position of `body_name` in the output arrays."""
        return self.body_names.index(body_name)

    def poses(self, q, consts):
        """
        Rotation (body frame -> ground) and origin position of every body.

        Parameters
        ----------
        q : (n_q,) array
        consts : (n_model_constants,) array, constants.filter('model').to_array()

        Returns
        -------
        R : (n_bodies, 3, 3)  vectors in body coordinates -> ground coordinates
        p : (n_bodies, 3)     body origins in the ground frame
        """
        eye = jnp.eye(3, dtype=q.dtype)
        R, p = [], []
        for s in self._spec:
            off = consts[s["offset_idx"]]
            for qi, axis in s["slides"]:
                off = off + axis * q[qi]
            Rl = eye
            for qi, K, K2 in s["hinges"]:
                th = q[qi]
                # Rodrigues: rotation by +th about the (unit) axis, child -> parent
                Rl = Rl @ (eye + jnp.sin(th) * K + (1.0 - jnp.cos(th)) * K2)
            if s["parent"] < 0:
                R.append(Rl)
                p.append(off)
            else:
                Rp = R[s["parent"]]
                R.append(Rp @ Rl)
                p.append(p[s["parent"]] + Rp @ off)
        return jnp.stack(R)[self._out], jnp.stack(p)[self._out]
