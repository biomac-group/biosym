"""
Build the 1280x720 spoiler images of the advanced examples from existing project material.

    env -u PYTHONPATH uv run python docs/_static/projects/make_spoilers.py

``dorschky2019.png`` needs the FK dump written by the snippet in the report (P02 normwalking, stick figure);
the others only need images inside ``biosym_projects``.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BG = "#14181e"
FG = "#e6e9ee"
MUTED = "#8b94a3"
OUT = Path(__file__).resolve().parent
PROJ = Path("/Users/markusgambietz/PhD/01_Python_Projects/biosym_projects")
FK = Path("/private/tmp/claude-501/-Users-markusgambietz-PhD-01-Python-Projects-biosym/"
          "c8058aeb-68fc-46a5-8470-31850738a7cc/scratchpad/p02_fk.npz")
W, H = 1280, 720


def canvas():
    return Image.new("RGB", (W, H), BG)


def title(fig, name, sub):
    fig.text(0.05, 0.12, name, color=FG, fontsize=30, weight="bold", va="bottom")
    fig.text(0.05, 0.06, sub, color=MUTED, fontsize=14, va="bottom")


def dorschky():
    d = np.load(FK)
    j, con = d["j"], np.unique(np.sort(d["c"], axis=1), axis=0)
    con = [c for c in con if c[1] < 7]
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0.2, 1, 0.78], facecolor=BG)
    frames = np.linspace(0, 100, 8, endpoint=False).astype(int)
    shift = 0.38
    for k, f in enumerate(frames):
        x = j[f, :, 0] + k * shift - j[f, 0, 0] * 0  # pelvis moves with the cycle
        x = j[f, :, 0] - j[0, 0, 0] + k * shift - (j[f, 0, 0] - j[0, 0, 0]) + 0.0
        a = 0.25 + 0.75 * (k + 1) / len(frames)
        for i, c in enumerate(con):
            col = "#ff9f43" if c[0] in (1, 2) or c[1] in (2, 3) and c[0] in (1, 2) else "#4cc3ff"
            if 1 <= c[0] <= 3 or (c[0] == 0 and c[1] == 1):
                col = "#ff9f43"
            elif 4 <= c[0] <= 6 or (c[0] == 0 and c[1] == 4):
                col = "#4cc3ff"
            else:
                col = "#c9d1dc"
            ax.plot(x[c], j[f, c, 1], color=col, lw=4, alpha=a, solid_capstyle="round")
        ax.scatter(x[:7], j[f, :7, 1], s=22, color=FG, alpha=a, zorder=3)
        ax.plot([x[0], x[7]], [j[f, 0, 1], j[f, 7, 1]], color="#c9d1dc", lw=4, alpha=a, solid_capstyle="round")
    ax.axhline(min(j[..., 1].min() - 0.02, 0), color="#3a4352", lw=2)
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, 8 * shift + 0.3)
    ax.axis("off")
    title(fig, "dorschky2019", "Gait from IMU data by optimal control of a planar musculoskeletal model (P02, normal walking)")
    fig.savefig(OUT / "dorschky2019.png", facecolor=BG)
    plt.close(fig)


def fit(img, box):
    bw, bh = box
    s = min(bw / img.width, bh / img.height)
    return img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)


def threed():
    src = Image.open(PROJ / "3d_simulations/results/figure4c_render.png").convert("RGB")
    a = np.asarray(src).astype(float) / 255
    white = a.min(axis=2)                      # 1 = white background
    alpha = np.clip((1 - white) * 3, 0, 1)
    rgba = np.dstack([a, alpha])
    rgba[..., :3] = np.where(alpha[..., None] > 0, np.clip((a - (1 - alpha[..., None])) / np.maximum(alpha[..., None], 1e-3), 0, 1), 0)
    im = Image.fromarray((rgba * 255).astype(np.uint8), "RGBA")
    im = fit(im, (W - 80, 480))
    c = canvas()
    c.paste(im, ((W - im.width) // 2, 60), im)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    fig.figimage(np.asarray(c), 0, 0)
    title(fig, "3d_simulations", "Predictive 3D walking and running with a muscle-driven SIPP model and a learned state prior")
    fig.savefig(OUT / "3d_simulations.png", facecolor=BG)
    plt.close(fig)


def imu():
    src = Image.open(PROJ / "imu_uncertainty/plot/examples/P02_normwalking_comparison.png").convert("RGB")
    top = src.crop((0, 55, src.width, int(src.height * 0.525)))
    top = fit(top, (W - 120, 440))
    c = canvas()
    c.paste(top, ((W - top.width) // 2, 130))
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    fig.figimage(np.asarray(c), 0, 0)
    title(fig, "imu_uncertainty", "Learned, state-dependent IMU measurement uncertainty and a pose prior for gait tracking")
    fig.savefig(OUT / "imu_uncertainty.png", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    dorschky()
    threed()
    imu()
