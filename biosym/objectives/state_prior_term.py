import os
import re
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from biosym.constraints.dynamics import calc_forces
from biosym.objectives.base_objective import BaseObjective
from biosym.utils import state_prior


class Objective(BaseObjective):
    """
    Learned state prior: reconstruction negative log-likelihood of the gait state.

    Each node's pose, velocity and ground reaction forces (50 features, see
    :mod:`biosym.utils.state_prior`) are encoded with the posterior mean and
    decoded; the cost is the Gaussian NLL of the input under the decoder's
    predicted mean and variance, averaged over features and nodes. The KL term
    of the VAE loss is a training term and is not used here.

    Needs a 3D model with the 23 prior coordinates (hips, knees, ankles, lumbar,
    arms, by name), y up, and ground contact forces named ``..._r_x`` /
    ``..._l_x`` (and y, z), summed per foot.

    A model whose coordinates are not the prior's (other names, a split
    lumbar joint, another shoulder) subclasses this objective and overrides
    `_init_coordinates` and `coordinate_map`: the map gives the 23 prior
    coordinates as the gait3d model would have them, and the prior velocities
    follow from its Jacobian (``jax.jvp``). The subclass can live outside
    biosym; the yaml then names its file (``name: path/to/objective.py``).

    Parameters
    ----------
    right_tag, left_tag : str, optional
        Side marker in the external-force names, ``f_calcn_r_x`` -> ``r``.
        Defaults "r" and "l".
    """

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings
        self.n_nodes = int(settings["nnodes"])

        prior = state_prior.load_state_prior()
        self.prior = prior
        self._init_coordinates(model, prior)
        self.knee_idx = [prior["coord_names"].index(n) for n in prior["knee_names"]]

        self.force_idx = {
            side: self._side_indices(model.ext_forces.names, kwargs.get(f"{side}_tag", tag))
            for side, tag in (("right", "r"), ("left", "l"))
        }
        consts = model.default_constants
        self.body_weight = float(model.reference_body_weight())
        self.obj_settings = {"constants": consts}

    def _init_coordinates(self, model, prior):
        """
        Locate the prior coordinates in the model by name (sets ``self.cols``).

        Parameters
        ----------
        model : BiosymModel
            Model with every coordinate of ``prior["coord_names"]``.
        prior : dict
            Packaged prior from :func:`biosym.utils.state_prior.load_state_prior`.
        """
        names = [str(n).removeprefix("q_") for n in model.coordinates.names]
        missing = [n for n in prior["coord_names"] if n not in names]
        if missing:
            raise ValueError(f"state_prior_term: model lacks prior coordinates {missing}.")
        self.cols = np.array([names.index(n) for n in prior["coord_names"]], dtype=int)

    def coordinate_map(self, q):
        """
        Give the 23 prior coordinates of one node, in the convention of the gait3d model (knee flexion negative).

        Parameters
        ----------
        q : jax.Array
            The model's coordinate vector of one node.

        Returns
        -------
            The prior coordinates in the order of ``prior["coord_names"]``.
        """
        return q[jnp.asarray(self.cols)]

    @staticmethod
    def _side_indices(names, tag):
        """Indices of the x, y, z external forces of one side, grouped by axis."""
        out = {}
        for axis in "xyz":
            pat = re.compile(rf"_{re.escape(tag)}_{axis}$", re.IGNORECASE)
            out[axis] = [i for i, n in enumerate(names) if pat.search(str(n))]
            if not out[axis]:
                raise ValueError(f"state_prior_term: no external force matches '*_{tag}_{axis}'.")
        return out

    def _get_info(self):
        return {
            "name": os.path.splitext(os.path.basename(__file__))[0],
            "description": "Reconstruction NLL of the learned gait-state prior.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
            "n_nodes": self.n_nodes,
            "cols": jnp.asarray(self.cols) if getattr(self, "cols", None) is not None else None,
            "knee_idx": self.knee_idx,
            "force_idx": {s: {a: jnp.asarray(v) for a, v in d.items()} for s, d in self.force_idx.items()},
            "body_weight": self.body_weight,
        }

    def get_objfun(self):
        fun = partial(objfun, model=self.model, settings=self.obj_settings,
                      info=self._get_info(), prior=self.prior, coordinate_map=self.coordinate_map)
        return jax.jit(fun)

    def get_gradient(self):
        fun = partial(objfun, model=self.model, settings=self.obj_settings,
                      info=self._get_info(), prior=self.prior, coordinate_map=self.coordinate_map)
        return jax.jit(jax.grad(fun, argnums=[0, 1]))


def _foot_force(ext, idx, body_weight):
    return jnp.stack([jnp.sum(ext[:, idx[a]], axis=1) for a in "xyz"], axis=-1) / body_weight


def objfun(states, globals_, model, settings, info, prior, coordinate_map=None):
    """
    Mean reconstruction NLL of the learned prior over the nodes.

    Parameters
    ----------
    states : States
        Batched optimization states; contact forces are derived per node.
    globals_ : Globals
        Unused.
    model : Model
        Provides the contact model.
    settings : dict
        Fixed model constants.
    info : dict
        Knee positions, force indices and body weight.
    prior : dict
        Packaged prior from :func:`biosym.utils.state_prior.load_state_prior`.
    coordinate_map : callable, optional
        One node's coordinate vector to the 23 prior coordinates (`Objective.coordinate_map`); the prior velocities are
        its directional derivative along ``qd``. Default: the columns ``info["cols"]``.

    Returns
    -------
    jax.Array
        Scalar NLL.
    """
    filled = jax.vmap(calc_forces, in_axes=(0, None, None))(
        states[: info["n_nodes"]], model, settings["constants"]
    )
    if coordinate_map is None:
        q_prior, qd_prior = filled.q[:, info["cols"]], filled.qd[:, info["cols"]]
    else:
        q_prior, qd_prior = jax.vmap(lambda q, qd: jax.jvp(coordinate_map, (q,), (qd,)))(filled.q, filled.qd)
    ext = filled.ext_forces
    feats = state_prior.features_from_state(
        q_prior,
        qd_prior,
        _foot_force(ext, info["force_idx"]["right"], info["body_weight"]),
        _foot_force(ext, info["force_idx"]["left"], info["body_weight"]),
        info["knee_idx"],
    )
    return jnp.mean(state_prior.nll_per_node(feats, prior["params"], prior["meta"]))
