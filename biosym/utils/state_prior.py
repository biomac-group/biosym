"""
JAX forward pass of the BiomechPriorVAE state prior (50 features).

The prior is the learned state prior of "Closing the realism gap in physics-based
gait simulations with a learned state prior". It scores a gait state with the
Gaussian negative log-likelihood of its *reconstruction*: the posterior mean of
the encoder is decoded and compared to the input under the decoder's predicted
variance. The KL term is a training-only term and is not part of the score.

Features (50): 23 coordinates, their 23 velocities, then per foot the vertical
force and the magnitude of the horizontal force, in body weights. Pelvis, subtalar
and MTP coordinates are not part of the prior.

Numerical details that deviate from a textbook VAE and are reproduced from the
PyTorch reference (checked by ``tests/test_state_prior.py``):

* ``LayerNorm`` eps is 1e-5; ``RMSNorm`` eps is ``finfo(float32).eps`` and not a
  function of the working precision.
* GELU is the exact (erf) form.
* decoder log-variance is ``8 * tanh(x)``; the variance in physical units is the
  decoder variance times ``scale**2``.
* the variance is floored at 1e-6 with a straight-through gradient, as
  ``torch.nn.functional.gaussian_nll_loss`` does.
* the horizontal force magnitude is ``sqrt(Fx^2 + Fz^2 + 1e-12)``.
* knee angle and knee velocity enter with flipped sign (the training data count
  knee flexion positive, the OpenSim gait3d model negative).
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import jax
import jax.numpy as jnp
import numpy as np

PRIOR_FILE = "state_prior_q_qdot_F_50.npz"

_WEIGHTS = (
    "enc_ln_w", "enc_ln_b", "enc_w1", "enc_b1", "enc_w2", "enc_b2", "enc_rms_w",
    "enc_w3", "enc_b3", "mu_w", "mu_b", "dec_w1", "dec_b1", "dec_rms_w",
    "dec_w2", "dec_b2", "dec_w3", "dec_b3", "scaler_mean", "scaler_scale",
)


@lru_cache(maxsize=1)
def load_state_prior():
    """
    Load the packaged state prior.

    Returns
    -------
    dict
        ``"params"`` (dict of float32 numpy arrays), ``"coord_names"`` (23 names,
        the order of the coordinate and velocity features), ``"knee_names"`` and
        ``"meta"`` (provenance strings and numerical constants).
    """
    path = resources.files("biosym").joinpath("data", "priors", PRIOR_FILE)
    with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
        params = {k: np.asarray(z[k], dtype=np.float32) for k in _WEIGHTS}
        meta = {k: z[k].item() for k in z.files if k not in _WEIGHTS and z[k].ndim == 0}
        coord_names = [str(n) for n in z["coord_names"]]
        knee_names = [str(n) for n in z["knee_names"]]
    return {"params": params, "coord_names": coord_names, "knee_names": knee_names, "meta": meta}


def _layer_norm(x, w, b, eps):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps) * w + b


def _rms_norm(x, w, eps):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _gelu(x):
    return jax.nn.gelu(x, approximate=False)


def prior_forward(x_scaled, params, meta):
    """
    Encode with the posterior mean and decode.

    Parameters
    ----------
    x_scaled : jax.Array
        Standardised features, shape ``(..., 50)``.
    params : dict
        Weights as returned by :func:`load_state_prior`.
    meta : dict
        Numerical constants as returned by :func:`load_state_prior`.

    Returns
    -------
    tuple of jax.Array
        Decoder mean and variance in standardised units, each ``(..., 50)``.
    """
    p = {k: jnp.asarray(v, dtype=x_scaled.dtype) for k, v in params.items()}
    rms_eps = float(meta["rms_eps"])
    h = _layer_norm(x_scaled, p["enc_ln_w"], p["enc_ln_b"], float(meta["ln_eps"]))
    h = _gelu(h @ p["enc_w1"] + p["enc_b1"])
    h = _gelu(h @ p["enc_w2"] + p["enc_b2"])
    h = _rms_norm(h, p["enc_rms_w"], rms_eps)
    h = h @ p["enc_w3"] + p["enc_b3"]
    z = h @ p["mu_w"] + p["mu_b"]

    d = _gelu(z @ p["dec_w1"] + p["dec_b1"])
    d = _rms_norm(d, p["dec_rms_w"], rms_eps)
    d = _gelu(d @ p["dec_w2"] + p["dec_b2"])
    d = d @ p["dec_w3"] + p["dec_b3"]
    n = x_scaled.shape[-1]
    mu = d[..., :n]
    var = jnp.exp(jnp.tanh(d[..., n:]) * float(meta["logvar_scale"]))
    return mu, var


def features_from_state(q, qd, grf_right, grf_left, knee_idx, force_eps=1e-12):
    """
    Assemble the 50 features from a gait state.

    Parameters
    ----------
    q, qd : jax.Array
        The 23 prior coordinates and velocities, shape ``(..., 23)``, in the order
        of ``coord_names``.
    grf_right, grf_left : jax.Array
        Summed ground reaction force per foot ``[Fx, Fy, Fz]`` in body weights,
        y up, shape ``(..., 3)``.
    knee_idx : array-like of int
        Positions of the two knee coordinates within the 23.
    force_eps : float
        Added under the square root of the horizontal force magnitude.

    Returns
    -------
    jax.Array
        Features ``(..., 50)``, unscaled: ``[q, qd, Fy_r, Flat_r, Fy_l, Flat_l]``.
    """
    sign = jnp.ones(q.shape[-1], dtype=q.dtype).at[jnp.asarray(knee_idx)].set(-1.0)

    def horizontal(g):
        return jnp.sqrt(g[..., 0] ** 2 + g[..., 2] ** 2 + force_eps)

    forces = jnp.stack(
        [grf_right[..., 1], horizontal(grf_right), grf_left[..., 1], horizontal(grf_left)], axis=-1
    )
    return jnp.concatenate([q * sign, qd * sign, forces], axis=-1)


def nll_per_node(features, params, meta):
    """
    Reconstruction NLL of each node, averaged over the 50 features.

    Equal to ``torch.nn.functional.gaussian_nll_loss(..., reduction='none').mean(-1)``
    of the reference, in physical units.

    Parameters
    ----------
    features : jax.Array
        Unscaled features ``(..., 50)``.
    params, meta : dict
        As returned by :func:`load_state_prior`.

    Returns
    -------
    jax.Array
        NLL per node, shape ``features.shape[:-1]``.
    """
    mean = jnp.asarray(params["scaler_mean"], dtype=features.dtype)
    scale = jnp.asarray(params["scaler_scale"], dtype=features.dtype)
    mu, var = prior_forward((features - mean) / scale, params, meta)
    recon = mu * scale + mean
    var = var * scale**2
    floor = float(meta["nll_var_floor"])
    # torch clamps the variance without blocking the gradient.
    var = var + jax.lax.stop_gradient(jnp.maximum(var, floor) - var)
    return jnp.mean(0.5 * (jnp.log(var) + (recon - features) ** 2 / var), axis=-1)
