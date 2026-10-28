# Skill: pip-sandbox-harness
# description: Sets up a clean, isolated virtualenv, pip installs the local version of biosym, executes a paper replication script (e.g., Dorschky 2019), and records convergence graphs without touching development files.

## Overview

The **pip-sandbox-harness** skill encapsulates the full lifecycle of running a scientific paper reimplementation in a clean, isolated Python virtual environment. It ensures that the Reimplementation Intern tests only the public, *pip-installed* version of `biosym` — never the local development source — thereby faithfully replicating the exact end-user experience.

---

## When to Use This Skill

Use this skill whenever you are asked to:
- Replicate a scientific paper using `biosym` (e.g., Dorschky 2019, Ackermann 2010).
- Validate that the **public pip release** of `biosym` exposes all API surface needed for a given paper.
- Benchmark the JAX-backed solver speed against original paper computation times.
- Record convergence plots for a replication run without modifying any core package files.

---

## Step-by-Step Workflow

### Step 1 — Locate the Repository Root

Find the root of the `biosym` repository (the folder containing `pyproject.toml`). All sandbox operations are executed from here, but the virtualenv is created *outside* the development tree.

```bash
# Confirm you are in the repository root
ls pyproject.toml
```

### Step 2 — Create an Isolated Sandbox Directory

Create a sandboxed working directory that lives *outside* the source tree so that file outputs never contaminate git-tracked files.

```bash
SANDBOX_DIR=~/.biosym_sandbox/<paper_slug>
mkdir -p "$SANDBOX_DIR"
cd "$SANDBOX_DIR"
```

Replace `<paper_slug>` with a short kebab-case identifier for the paper being replicated, e.g., `dorschky2019`.

### Step 3 — Create a Clean Virtual Environment

```bash
python3 -m venv "$SANDBOX_DIR/.venv"
source "$SANDBOX_DIR/.venv/bin/activate"
```

**Critical rule**: Never `source` the development `.venv` at the repo root. Only activate the sandbox venv created in this step.

### Step 4 — Install the Local `biosym` as a Pip Package

Install the local checkout as a *wheel* (not editable install) to faithfully replicate what an end-user would receive from PyPI:

```bash
# Build a wheel from the current source
cd /path/to/biosym/repo
pip install build
python -m build --wheel --outdir "$SANDBOX_DIR/dist/"

# Install the built wheel into the sandbox venv
pip install "$SANDBOX_DIR/dist/biosym-*.whl"
```

> **Why not `pip install -e .`?** An editable install lets Python see local source changes immediately. A wheel install freezes the package at the point of build, which is what pip users get. This is the correct mode for API surface testing.

### Step 5 — Install Additional Runtime Dependencies

Install any paper-specific dependencies (e.g., for data loading or plotting) that are not part of the core `biosym` package:

```bash
pip install matplotlib numpy pandas
# Install the dashboard extras if logging is needed:
pip install "biosym[dashboard]"
```

### Step 6 — Write or Copy the Replication Script

Create the paper's replication script inside `$SANDBOX_DIR/`. The script **must**:
1. Import only from `biosym`'s public API (no `from biosym.internals import ...` or direct edits to core files).
2. Accept the path to the `biosym` example model files as a configurable variable at the top.
3. Enable IPOPT iteration logging via `ocp.enable_logging(log_interval=100, launch_dashboard=False)`.
4. Save convergence data to a CSV after solving.
5. Save the OCP solution pickle to `$SANDBOX_DIR/results/<paper_slug>.pkl`.

**Minimal replication script template** (`$SANDBOX_DIR/replicate_<paper_slug>.py`):

```python
"""
Replication of <Paper Full Citation>
Sandbox script — runs only against the pip-installed biosym wheel.
"""
import time
import os
import pandas as pd

# ── Configuration ──────────────────────────────────────────────
PAPER_SLUG = "dorschky2019"
MODEL_FILE = os.path.expanduser("~/.biosym_sandbox/<paper_slug>/models/gait2d_torque.yaml")
OCP_YAML   = os.path.expanduser("~/.biosym_sandbox/<paper_slug>/ocp_config.yaml")
OUTPUT_DIR = os.path.expanduser("~/.biosym_sandbox/<paper_slug>/results/")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Biosym imports (public API only) ───────────────────────────
from biosym.ocp import collocation

# ── Set up and solve OCP ───────────────────────────────────────
ocp = collocation.Collocation(OCP_YAML)
ocp.enable_logging(log_interval=50, launch_dashboard=False)

t0 = time.perf_counter()
x, info = ocp.solve()
elapsed = time.perf_counter() - t0

print(f"[{PAPER_SLUG}] Solved in {elapsed:.1f}s | IPOPT status: {info['status_msg']}")

# ── Save convergence log ───────────────────────────────────────
if ocp.iteration_logger is not None:
    df = ocp.iteration_logger.get_dataframe()
    df.to_csv(os.path.join(OUTPUT_DIR, f"{PAPER_SLUG}_convergence.csv"), index=False)
    print(f"Convergence log saved → {OUTPUT_DIR}/{PAPER_SLUG}_convergence.csv")
```

### Step 7 — Run the Replication Script

```bash
cd "$SANDBOX_DIR"
python replicate_<paper_slug>.py 2>&1 | tee run_log.txt
```

Capture all stdout/stderr to `run_log.txt` so that IPOPT output, warnings, and friction notes are preserved.

### Step 8 — Record Convergence Graphs

After the solve completes, generate and save convergence figures using the logged data:

```bash
python - <<'EOF'
import pandas as pd
import matplotlib.pyplot as plt
import os

OUTPUT_DIR = os.path.expanduser("~/.biosym_sandbox/<paper_slug>/results/")
df = pd.read_csv(os.path.join(OUTPUT_DIR, "<paper_slug>_convergence.csv"))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Objectives
obj_cols = [c for c in df.columns if c not in ("iteration",) and not c.startswith("Constraint_")]
for col in obj_cols:
    axes[0].semilogy(df["iteration"], df[col], label=col)
axes[0].set_title("Objective Convergence")
axes[0].set_xlabel("Iteration")
axes[0].set_ylabel("Weighted Value (log scale)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Constraints
con_cols = [c for c in df.columns if c.startswith("Constraint_")]
for col in con_cols:
    axes[1].semilogy(df["iteration"], df[col], label=col.replace("Constraint_", ""))
axes[1].set_title("Constraint Violation")
axes[1].set_xlabel("Iteration")
axes[1].set_ylabel("L1 Violation (log scale)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "<paper_slug>_convergence.png"), dpi=150)
print("Convergence graph saved.")
EOF
```

### Step 9 — Log API Friction

During and after the replication, maintain a live friction log in `$SANDBOX_DIR/friction_log.md`:

```markdown
# API Friction Log — <Paper Slug>

## Missing Features
- [ ] <describe missing class or method>

## Stupid Hacks
- <workaround description and reason>

## Confusing Interfaces
- <method name>: <what was confusing>
```

### Step 10 — Deactivate Sandbox

```bash
deactivate
```

---

## Output Artifacts

After a successful run, the sandbox directory should contain:

| File | Description |
|------|-------------|
| `results/<slug>_convergence.csv` | Per-iteration objective and constraint values |
| `results/<slug>_convergence.png` | Convergence plot (objectives + constraints) |
| `results/<slug>.pkl` | Full OCP solution pickle |
| `run_log.txt` | Complete stdout/stderr from the solve run |
| `friction_log.md` | API gaps, hacks, and friction points |

---

## Rules & Constraints

1. **Never import from the repo source directly.** All imports must resolve to the installed wheel in `$SANDBOX_DIR/.venv`.
2. **Never modify files inside the `biosym/` source directory** during a replication run.
3. **All output files go to `$SANDBOX_DIR/results/`**, never to the repo root.
4. **Never commit the sandbox directory** to git. The `.gitignore` should exclude `~/.biosym_sandbox/`.
5. If `biosym.ocp.collocation.Collocation` raises an `ImportError` for a missing public class, that is a **Gap** to log in `friction_log.md` — do not monkey-patch the installed package.
