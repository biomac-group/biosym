# Skill: gait-comparison-plotter
# description: Automatically loads kinematics, joint angles, and ground reaction force (GRF) data from the solved OCP, compares them against target clinical gait databases, and draws comparative charts.

## Overview

The **gait-comparison-plotter** skill produces publication-quality comparative plots between `biosym` OCP solutions and reference clinical gait databases (e.g., Winter 1991, Schwartz 2008, Horst 2019). It reads from solved OCP pickle files (`.pkl`) and from `.mot`/`.trc` data files in `example_data/`, normalizes both to the gait cycle, and renders side-by-side comparison figures.

---

## When to Use This Skill

Use this skill whenever you need to:
- Compare a solved `biosym` OCP trajectory against normative gait data.
- Visualize joint angles (hip, knee, ankle), pelvis kinematics, or ground reaction forces (GRF).
- Produce figures for the **Section A: Scientific & Performance Report** of a paper replication.
- Sanity-check OCP solutions for physical plausibility before reporting results.

---

## Prerequisites

- A solved OCP pickle file at a known path (e.g., `~/.biosym/<slug>.pkl`).
- Reference data files in `.mot` format (OpenSim Storage format) — the `example_data/` directory already contains:
  - `example_data/gait_avg_joint_angles.mot` — normative joint angle curves
  - `example_data/grf_data.mot` — normative ground reaction force curves
  - `example_data/ik_data.mot` — inverse kinematics data (raw marker-based)
- Python packages: `matplotlib`, `numpy`, `pandas` (all standard `biosym` dependencies).

---

## Step-by-Step Workflow

### Step 1 — Load the Solved OCP Result

```python
import cloudpickle
import os

RESULT_PKL = os.path.expanduser("~/.biosym/<paper_slug>.pkl")

with open(RESULT_PKL, "rb") as f:
    (x, info, settings) = cloudpickle.load(f)

# x is a StatesDict (stacked across nodes)
# info is the IPOPT info dict
# settings is the collocation settings dict
print(f"OCP status: {info.get('status_msg', 'unknown')}")
print(f"Nodes: {settings['nnodes']}")
```

### Step 2 — Extract Kinematics and GRF from the OCP Solution

The OCP solution `x` is a `StatesDict` (or a tuple `(states, globals)`). Extract the model state matrix:

```python
import numpy as np

# x may be a tuple (states, globals) for multi-node problems
if isinstance(x, tuple):
    states_x, globals_x = x
else:
    states_x = x
    globals_x = None

# states_x.states.model is shape (nnodes, n_states)
q_solution = np.array(states_x.states.model)  # generalized coordinates
nnodes = q_solution.shape[0]

# Normalize to gait cycle percentage (0–100%)
gait_cycle_pct = np.linspace(0, 100, nnodes)
```

The column ordering of `q_solution` matches `model.coordinates['names']`. Load the model to recover coordinate names:

```python
from biosym.model.model import load_model

model_file = settings["settings"]["model"]
model = load_model(model_file)
coord_names = model.coordinates["names"]
print("Coordinates:", coord_names)
```

### Step 3 — Load Reference Normative Data from `.mot` Files

`.mot` files are tab-separated text files with a header section ending at `endheader`. Parse them as follows:

```python
import pandas as pd

def load_mot_file(filepath: str) -> pd.DataFrame:
    """Parse an OpenSim .mot Storage file into a DataFrame."""
    with open(filepath, "r") as f:
        lines = f.readlines()

    # Find the header end marker
    header_end = 0
    for i, line in enumerate(lines):
        if line.strip().lower() == "endheader":
            header_end = i + 1
            break

    # The line after 'endheader' contains column names
    df = pd.read_csv(
        filepath,
        sep="\t",
        skiprows=header_end,
        engine="python",
    )
    return df


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

ref_joint_angles = load_mot_file(os.path.join(REPO_ROOT, "example_data", "gait_avg_joint_angles.mot"))
ref_grf = load_mot_file(os.path.join(REPO_ROOT, "example_data", "grf_data.mot"))
ref_ik = load_mot_file(os.path.join(REPO_ROOT, "example_data", "ik_data.mot"))
```

### Step 4 — Normalize Reference Data to Gait Cycle

The reference `.mot` files use time (seconds) as the first column. Normalize to 0–100% gait cycle:

```python
def normalize_to_gait_cycle(df: pd.DataFrame, time_col: str = "time") -> pd.DataFrame:
    """Linearly normalize the time column to 0–100% gait cycle."""
    t = df[time_col].values
    t_norm = (t - t[0]) / (t[-1] - t[0]) * 100.0
    df = df.copy()
    df[time_col] = t_norm
    return df

ref_joint_angles_norm = normalize_to_gait_cycle(ref_joint_angles)
ref_grf_norm = normalize_to_gait_cycle(ref_grf)
```

### Step 5 — Map OCP Coordinates to Reference Column Names

Build a mapping between `biosym` coordinate names (from `model.coordinates['names']`) and the reference `.mot` column names. This mapping is paper- and model-specific; document it explicitly in the replication script.

Example for the `gait2d_torque` model:

```python
# Keys: biosym coordinate names | Values: reference .mot column names
COORD_TO_REF = {
    "hip_flexion_r":   "hip_flexion_r",    # degrees
    "knee_angle_r":    "knee_angle_r",      # degrees
    "ankle_angle_r":   "ankle_angle_r",     # degrees
    "pelvis_tilt":     "pelvis_tilt",       # degrees
    "pelvis_tx":       None,                # skip (forward progression, no normative target)
    "pelvis_ty":       "pelvis_ty",         # meters (vertical)
}

# Conversion: biosym uses radians internally; reference data uses degrees
RAD_TO_DEG = 180.0 / np.pi
```

### Step 6 — Interpolate OCP Solution to Match Reference Grid

Interpolate the OCP solution onto the same 0–100% grid as the reference data for direct comparison:

```python
from scipy.interpolate import interp1d

def interpolate_to_grid(y_values: np.ndarray, source_pct: np.ndarray, target_pct: np.ndarray) -> np.ndarray:
    """Interpolate y_values from source_pct grid onto target_pct grid."""
    f = interp1d(source_pct, y_values, kind="cubic", fill_value="extrapolate")
    return f(target_pct)

ref_pct = ref_joint_angles_norm["time"].values
```

### Step 7 — Plot Joint Angle Comparisons

```python
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

JOINTS_TO_PLOT = [
    ("hip_flexion_r",  "Hip Flexion (R)",  "°"),
    ("knee_angle_r",   "Knee Angle (R)",   "°"),
    ("ankle_angle_r",  "Ankle Angle (R)",  "°"),
    ("pelvis_tilt",    "Pelvis Tilt",      "°"),
]

fig = plt.figure(figsize=(16, 10))
fig.suptitle("Joint Kinematics: biosym OCP vs. Normative Data", fontsize=14, fontweight="bold")

gs = gridspec.GridSpec(2, len(JOINTS_TO_PLOT) // 2 + len(JOINTS_TO_PLOT) % 2, hspace=0.45, wspace=0.35)

for idx, (coord, label, unit) in enumerate(JOINTS_TO_PLOT):
    ax = fig.add_subplot(gs[idx // (len(JOINTS_TO_PLOT) // 2), idx % (len(JOINTS_TO_PLOT) // 2)])

    ref_col = COORD_TO_REF.get(coord)
    if ref_col and ref_col in ref_joint_angles_norm.columns:
        ref_y = ref_joint_angles_norm[ref_col].values
        ax.plot(ref_pct, ref_y, color="steelblue", linewidth=2, label="Normative (mean)", zorder=3)

        # If std columns exist (e.g., hip_flexion_r_std), shade them
        std_col = ref_col + "_std"
        if std_col in ref_joint_angles_norm.columns:
            ref_std = ref_joint_angles_norm[std_col].values
            ax.fill_between(ref_pct, ref_y - ref_std, ref_y + ref_std,
                            alpha=0.2, color="steelblue", label="±1 SD")

    # OCP solution
    if coord in coord_names:
        coord_idx = list(coord_names).index(coord)
        ocp_y = q_solution[:, coord_idx] * RAD_TO_DEG  # convert rad → deg
        ocp_y_interp = interpolate_to_grid(ocp_y, gait_cycle_pct, ref_pct)
        ax.plot(ref_pct, ocp_y_interp, color="tomato", linewidth=2.5,
                linestyle="--", label="biosym OCP", zorder=4)

    ax.set_title(label, fontsize=10)
    ax.set_xlabel("Gait Cycle (%)", fontsize=8)
    ax.set_ylabel(unit, fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(0, 100)

plt.savefig(os.path.join(OUTPUT_DIR, f"{PAPER_SLUG}_joint_angles.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Joint angle comparison saved.")
```

### Step 8 — Plot Ground Reaction Force (GRF) Comparisons

```python
GRF_TO_PLOT = [
    # (biosym_column_in_grf_data, label, unit)
    ("ground_force_r_vy", "Vertical GRF (R)", "% BW"),
    ("ground_force_r_vx", "Anterior-Posterior GRF (R)", "% BW"),
]

fig, axes = plt.subplots(1, len(GRF_TO_PLOT), figsize=(12, 5), sharey=False)
fig.suptitle("Ground Reaction Forces: biosym OCP vs. Normative Data", fontsize=13, fontweight="bold")

ref_grf_pct = ref_grf_norm["time"].values

for ax, (grf_col, label, unit) in zip(axes, GRF_TO_PLOT):
    if grf_col in ref_grf_norm.columns:
        ref_grf_y = ref_grf_norm[grf_col].values
        ax.plot(ref_grf_pct, ref_grf_y, color="steelblue", linewidth=2,
                label="Normative (mean)")
        std_col = grf_col + "_std"
        if std_col in ref_grf_norm.columns:
            ref_grf_std = ref_grf_norm[std_col].values
            ax.fill_between(ref_grf_pct, ref_grf_y - ref_grf_std,
                            ref_grf_y + ref_grf_std, alpha=0.2, color="steelblue")

    # NOTE: GRF extraction from the OCP requires accessing contact constraint outputs.
    # This is model-specific. Log a friction point if the public API does not expose
    # per-node GRF vectors directly.
    ax.set_title(label)
    ax.set_xlabel("Gait Cycle (%)")
    ax.set_ylabel(unit)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(0, 100)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f"{PAPER_SLUG}_grf.png"), dpi=150, bbox_inches="tight")
plt.close()
print("GRF comparison saved.")
```

### Step 9 — Produce Summary Figure

Combine all plots into a single overview figure suitable for the SECTION A report:

```python
from matplotlib.image import imread

fig, axes = plt.subplots(1, 2, figsize=(20, 8))

for ax, img_name, title in [
    (axes[0], f"{PAPER_SLUG}_joint_angles.png", "Joint Kinematics"),
    (axes[1], f"{PAPER_SLUG}_grf.png",          "Ground Reaction Forces"),
]:
    img_path = os.path.join(OUTPUT_DIR, img_name)
    if os.path.exists(img_path):
        ax.imshow(imread(img_path))
        ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")

fig.suptitle(f"{PAPER_SLUG} — biosym vs. Normative Gait Data", fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, f"{PAPER_SLUG}_comparison_overview.png"), dpi=120, bbox_inches="tight")
plt.close()
print(f"Overview figure saved → {OUTPUT_DIR}/{PAPER_SLUG}_comparison_overview.png")
```

---

## Output Artifacts

| File | Description |
|------|-------------|
| `results/<slug>_joint_angles.png` | Per-joint angle comparison (OCP vs. normative) |
| `results/<slug>_grf.png` | Vertical & anterior-posterior GRF comparison |
| `results/<slug>_comparison_overview.png` | Combined overview figure |

---

## Friction Logging for GRF Extraction

Extracting per-node GRFs from the OCP solution is the most likely friction point. If the public API does not expose a clean method to reconstruct contact forces from `x`, log it in `friction_log.md` as a **Gap**:

```markdown
## Missing Features
- [ ] `biosym.ocp.Collocation` does not expose a `get_grf(x)` method.
      GRF extraction requires accessing internal constraint residuals, which
      are not part of the public API. Workaround: manually call
      `ocp.constraints.confun(x, globals)` and slice the ground contact block.
```

---

## Rules & Constraints

1. **Never hard-code column indices** for the coordinate array — always look up position via `model.coordinates['names']`.
2. **Always convert radians to degrees** before plotting against `.mot` reference data (which uses degrees).
3. **Handle missing reference columns gracefully** — if a reference column does not exist in the loaded `.mot` file, skip the trace and add a warning comment (do not crash).
4. **Store all figures in `OUTPUT_DIR`** (`~/.biosym_sandbox/<slug>/results/` or equivalent) — never write to the repo root.
5. **Log GRF extraction hacks** in `friction_log.md` — the comparison plotter should highlight, not hide, API gaps.
