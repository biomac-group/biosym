#!/usr/bin/env python3
"""
Export the BiomechPriorVAE (50-dim: q, qdot, GRF) to a single float32 ``.npz``.

Development-only: this script needs PyTorch, biosym itself does not.

    uv run --with torch --with numpy scripts/export_state_prior.py \
        --checkpoint scratch/priors/ws01/BiomechPriorVAE_best_50.pth \
        --scaler scratch/priors/ws01/scaler_50.pkl \
        --source-commit 2ae9d2d3d542646316c13b69fa06ef087a624136

Only the 50-feature variant is supported (23 coordinates, 23 velocities, 4 force
channels). The encoder's log-variance head is not exported: inference uses the
posterior mean, so only ``fc_mu`` is needed.

Two files are written:

* ``biosym/data/priors/state_prior_q_qdot_F_50.npz``: weights, scaler, constants,
  provenance (SHA-256 of the checkpoint and scaler, source repo and commit).
* ``tests/data/state_prior_reference.npz``: inputs and outputs of the original
  PyTorch pipeline (``VAEModelWrapper.reconstruct`` of the paper repository,
  50-dim branch), used by ``tests/test_state_prior.py``.

The reference pipeline below is a line-by-line copy of that wrapper, including
the details that differ from a textbook VAE:

* ``nn.RMSNorm(eps=None)`` uses ``torch.finfo(float32).eps``, not 1e-5/1e-6.
* ``nn.LayerNorm`` uses eps=1e-5 and has weight and bias; ``nn.RMSNorm`` has
  weight only.
* ``nn.GELU`` is the exact (erf) form.
* the decoder log-variance is ``tanh(x) * 8``; variance in physical units is
  ``var * scale**2``.
* ``gaussian_nll_loss`` clamps the variance at 1e-6 *without* blocking the
  gradient, and averages over all nodes and all 50 features.
* the force channels are ``[sum Fy, sqrt(sum Fx^2 + sum Fz^2 + 1e-12)]`` per foot.
* knee angle and knee velocity are sign-flipped before scaling.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

HIDDEN = 512
LATENT = 24
N_FEATURES = 50
SOURCE_REPO = "https://github.com/gambimar/BiomechPriorVAE"

# Order of the 27 non-pelvis coordinates in BioMAC's Gait3d (and in the MATLAB
# state vector). Subtalar and MTP (indices 5, 6, 12, 13) are dropped by the prior.
COORDS_27 = [
    "hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r",
    "ankle_angle_r", "subtalar_angle_r", "mtp_angle_r",
    "hip_flexion_l", "hip_adduction_l", "hip_rotation_l", "knee_angle_l",
    "ankle_angle_l", "subtalar_angle_l", "mtp_angle_l",
    "lumbar_extension", "lumbar_bending", "lumbar_rotation",
    "arm_flex_r", "arm_add_r", "arm_rot_r", "elbow_flex_r", "pro_sup_r",
    "arm_flex_l", "arm_add_l", "arm_rot_l", "elbow_flex_l", "pro_sup_l",
]
DROPPED = [5, 6, 12, 13]
KNEES = [3, 10]


class _CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def load_cpu_pickle(path):
    with open(path, "rb") as f:
        return _CPUUnpickler(f).load()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class BiomechPriorVAE(nn.Module):
    """Architecture of src/vaetrainer.py in the paper repository (50-dim)."""

    def __init__(self, num_dofs=N_FEATURES, latent_dim=LATENT, hidden_dim=HIDDEN):
        super().__init__()
        self.num_dofs = num_dofs
        self.encoder = nn.Sequential(
            nn.LayerNorm(num_dofs), nn.Linear(num_dofs, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.RMSNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.RMSNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 2 * num_dofs),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h).clamp(min=-10, max=10)

    def decode(self, x):
        x = self.decoder(x)
        return x[..., : self.num_dofs], torch.exp(torch.tanh(x[..., self.num_dofs:]) * 8)


def reference_nll(model, scaler, q27, qd27, grf6):
    """The 50-dim branch of VAEModelWrapper.reconstruct, with named inputs.

    ``grf6`` holds the per-foot force sums ``[Fx_r, Fy_r, Fz_r, Fx_l, Fy_l, Fz_l]``
    in body weights (the wrapper sums the per-contact forces itself).
    """
    fxr, fyr, fzr, fxl, fyl, fzl = grf6.unbind(dim=1)
    f_vec = torch.stack([
        fyr,
        torch.sqrt(fxr ** 2 + fzr ** 2 + 1e-12),
        fyl,
        torch.sqrt(fxl ** 2 + fzl ** 2 + 1e-12),
    ], dim=1)
    x = torch.cat([q27, qd27], dim=1)
    scaling = torch.ones(x.shape[1])
    scaling[KNEES + [k + 27 for k in KNEES]] = -1
    x = x * scaling
    keep = [i for i in range(27) if i not in DROPPED]
    keep = keep + [i + 27 for i in keep]
    x = torch.cat([x[:, keep], f_vec], dim=1)

    xs = (x - scaler["mean_"]) / scaler["scale_"]
    mu_latent, _ = model.encode(xs)
    mu_out, var_out = model.decode(mu_latent)
    recon = mu_out * scaler["scale_"] + scaler["mean_"]
    var = var_out * scaler["scale_"] ** 2
    # gaussian_nll_loss, written out for the per-row values; the batch value
    # below uses the library call itself.
    var_c = var.clone()
    with torch.no_grad():
        var_c.clamp_(min=1e-6)
    per_element = 0.5 * (torch.log(var_c) + (recon - x) ** 2 / var_c)
    batch = F.gaussian_nll_loss(recon, x, var, reduction="mean")
    return batch, per_element.mean(dim=1), x, mu_out, var_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--source-commit", required=True)
    ap.add_argument("--out", default=str(ROOT / "biosym/data/priors/state_prior_q_qdot_F_50.npz"))
    ap.add_argument("--reference-out", default=str(ROOT / "tests/data/state_prior_reference.npz"))
    args = ap.parse_args()

    model = BiomechPriorVAE()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"), strict=True)
    model.eval()
    # The scaler was pickled with CUDA tensors; remap them to CPU while unpickling.
    sc = load_cpu_pickle(args.scaler)
    scaler = {k: torch.as_tensor(sc[k], dtype=torch.float32).cpu() for k in ("mean_", "scale_")}
    assert scaler["mean_"].shape == (N_FEATURES,)

    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    names = [c for i, c in enumerate(COORDS_27) if i not in DROPPED]
    out = {
        "enc_ln_w": sd["encoder.0.weight"], "enc_ln_b": sd["encoder.0.bias"],
        "enc_w1": sd["encoder.1.weight"].T, "enc_b1": sd["encoder.1.bias"],
        "enc_w2": sd["encoder.3.weight"].T, "enc_b2": sd["encoder.3.bias"],
        "enc_rms_w": sd["encoder.5.weight"],
        "enc_w3": sd["encoder.6.weight"].T, "enc_b3": sd["encoder.6.bias"],
        "mu_w": sd["fc_mu.weight"].T, "mu_b": sd["fc_mu.bias"],
        "dec_w1": sd["decoder.0.weight"].T, "dec_b1": sd["decoder.0.bias"],
        "dec_rms_w": sd["decoder.2.weight"],
        "dec_w2": sd["decoder.3.weight"].T, "dec_b2": sd["decoder.3.bias"],
        "dec_w3": sd["decoder.5.weight"].T, "dec_b3": sd["decoder.5.bias"],
        "scaler_mean": scaler["mean_"].numpy(), "scaler_scale": scaler["scale_"].numpy(),
    }
    out = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in out.items()}
    out.update(
        coord_names=np.array(names),
        # Feature layout: 23 q, 23 qdot, then [Fy_r, Flat_r, Fy_l, Flat_l] in body weights.
        knee_names=np.array(["knee_angle_r", "knee_angle_l"]),
        ln_eps=np.float32(1e-5),
        rms_eps=np.float32(torch.finfo(torch.float32).eps),
        nll_var_floor=np.float32(1e-6),
        logvar_scale=np.float32(8.0),
        force_eps=np.float32(1e-12),
        sha256_checkpoint=np.array(sha256(args.checkpoint)),
        sha256_scaler=np.array(sha256(args.scaler)),
        source_repo=np.array(SOURCE_REPO),
        source_commit=np.array(args.source_commit),
        torch_version=np.array(torch.__version__),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB)")

    # ---- reference outputs of the original pipeline --------------------------
    rng = np.random.default_rng(0)
    n = 16
    mean, scale = scaler["mean_"].numpy(), scaler["scale_"].numpy()
    feat = mean + scale * rng.normal(0.0, 1.0, (n, N_FEATURES)).astype(np.float32)
    keep = [i for i in range(27) if i not in DROPPED]
    q27 = rng.normal(0.0, 0.3, (n, 27)).astype(np.float32)   # dropped columns: junk
    qd27 = rng.normal(0.0, 1.0, (n, 27)).astype(np.float32)
    q27[:, keep] = feat[:, :23]
    qd27[:, keep] = feat[:, 23:46]
    q27[:, KNEES] *= -1
    qd27[:, KNEES] *= -1
    fy_r, fy_l = feat[:, 46], feat[:, 48]
    flat_r, flat_l = np.abs(feat[:, 47]), np.abs(feat[:, 49])
    ang = rng.uniform(0, 2 * np.pi, (n, 2)).astype(np.float32)
    grf6 = np.stack([flat_r * np.cos(ang[:, 0]), fy_r, flat_r * np.sin(ang[:, 0]),
                     flat_l * np.cos(ang[:, 1]), fy_l, flat_l * np.sin(ang[:, 1])], axis=1)

    t_q = torch.tensor(q27, requires_grad=True)
    t_qd = torch.tensor(qd27, requires_grad=True)
    t_g = torch.tensor(grf6, requires_grad=True)
    batch, per_row, x_feat, mu_out, var_out = reference_nll(model, scaler, t_q, t_qd, t_g)
    batch.backward()
    Path(args.reference_out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.reference_out,
        q27=q27, qd27=qd27, grf6=grf6,
        features=x_feat.detach().numpy(),
        mu_out=mu_out.detach().numpy(), var_out=var_out.detach().numpy(),
        nll_rows=per_row.detach().numpy(), nll_batch=batch.detach().numpy(),
        grad_q27=t_q.grad.numpy(), grad_qd27=t_qd.grad.numpy(), grad_grf6=t_g.grad.numpy(),
    )
    print(f"wrote {args.reference_out}; batch NLL = {batch.item():.6f}")


if __name__ == "__main__":
    main()
