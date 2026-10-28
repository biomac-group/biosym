# Skill: boilerplate-budget-check
# description: Scans new PRs and warns the developer if the boilerplate code required to perform common tasks (loading models, running collocation, retrieving forces) exceeds a target budget (e.g., 5 lines of code).

## Overview

The **boilerplate-budget-check** skill audits `biosym`'s public API surface to ensure that researchers can accomplish canonical tasks in a minimal number of lines. It defines a **boilerplate budget** — a maximum line count for each task category — and statically analyses source files (examples, tests, scripts, and new PR diffs) to flag any violation of these budgets.

This enforces the Usability Architect's core mandate: *"Researchers should not have to interact with low-level solver functions directly. The public interface should remain high-level and declarative."*

---

## When to Use This Skill

Use this skill when:
- Reviewing a new PR that modifies the public API, examples, or collocation interface.
- Auditing the `examples/` directory after a refactor.
- Checking whether a proposed API addition simplifies or complicates user workflows.
- Producing a **DX (Developer Experience) regression report** that quantifies usability changes across versions.

---

## Boilerplate Budget Table

The following budgets define the **maximum number of non-comment, non-blank, non-import lines** required to complete each canonical task using only `biosym`'s public API:

| Task ID | Task Description | Budget (lines) |
|---------|-----------------|---------------|
| `T1` | Load a model from a YAML file | ≤ 2 |
| `T2` | Run a single-node standing OCP from a YAML file | ≤ 5 |
| `T3` | Run a multi-node walking OCP from a YAML file | ≤ 5 |
| `T4` | Enable iteration logging and retrieve a convergence DataFrame | ≤ 3 |
| `T5` | Access joint coordinate names from a loaded model | ≤ 2 |
| `T6` | Load an OCP solution from a saved `.pkl` file | ≤ 4 |
| `T7` | Extract the generalized coordinate trajectory from a solution | ≤ 3 |
| `T8` | Visualize the solution as a stick figure | ≤ 2 |

**Canonical reference implementations** for each task (see Section: Reference Snippets below) define the *baseline* — the minimum possible lines when the API is well-designed.

---

## Step-by-Step Audit Workflow

### Step 1 — Identify Files to Audit

When reviewing a PR or performing a general audit, collect all Python files that use `biosym`:

```bash
# All .py files that import biosym in the repository
grep -rl "from biosym\|import biosym" . \
  --include="*.py" \
  --exclude-dir=".venv" \
  --exclude-dir="__pycache__" \
  --exclude-dir=".git"
```

Focus specifically on:
- `examples/*.py` — canonical user-facing examples
- `tests/*.py` — integration tests (secondary)
- Any file changed in the PR diff

### Step 2 — Extract Task Snippets from Files

For each file, identify the code segment that performs each canonical task (T1–T8). Use the following markers to locate task boundaries:

- **T1/T2/T3** — Find the first `Collocation(` or `load_model(` call. Count lines from the first non-import line until the `solve()` call (inclusive).
- **T4** — Count from `enable_logging(` to `get_dataframe()` (inclusive).
- **T5** — Count from `load_model(` to `model.coordinates` access (inclusive).
- **T6** — Count from `open(` (with `cloudpickle.load`) to the closing of the file handle.
- **T7** — Count from solution variable to the first array access of `states.model`.
- **T8** — Count the `stickfigure` or `visualize` call lines.

### Step 3 — Count Effective Lines

When counting lines for a task snippet:

```python
def count_effective_lines(code_block: str) -> int:
    """
    Count non-blank, non-comment, non-import lines in a code block.
    These are the lines a researcher must *think about* to accomplish the task.
    """
    count = 0
    for line in code_block.splitlines():
        stripped = line.strip()
        if not stripped:
            continue          # blank line
        if stripped.startswith("#"):
            continue          # comment
        if stripped.startswith("import ") or stripped.startswith("from "):
            continue          # import statement
        count += 1
    return count
```

### Step 4 — Compare Against Budget

```python
BUDGETS = {
    "T1": 2,   # load_model
    "T2": 5,   # standing OCP (single-node)
    "T3": 5,   # walking OCP (multi-node)
    "T4": 3,   # enable_logging + get_dataframe
    "T5": 2,   # coordinate name access
    "T6": 4,   # load pkl solution
    "T7": 3,   # extract q trajectory
    "T8": 2,   # stick figure visualization
}

def check_budget(task_id: str, actual_lines: int) -> dict:
    budget = BUDGETS[task_id]
    status = "✅ PASS" if actual_lines <= budget else "❌ OVER BUDGET"
    delta = actual_lines - budget
    return {
        "task": task_id,
        "budget": budget,
        "actual": actual_lines,
        "delta": delta,
        "status": status,
    }
```

### Step 5 — Produce the Audit Report

Output a structured report with one row per task:

```
╔══════════════════════════════════════════════════════════════╗
║         BIOSYM BOILERPLATE BUDGET AUDIT REPORT              ║
╠══════╦══════════╦════════╦════════╦══════════════════════════╣
║ Task ║ Budget   ║ Actual ║ Delta  ║ Status                   ║
╠══════╬══════════╬════════╬════════╬══════════════════════════╣
║  T1  ║  ≤ 2     ║   2    ║   0    ║ ✅ PASS                  ║
║  T2  ║  ≤ 5     ║   7    ║  +2    ║ ❌ OVER BUDGET           ║
║  T3  ║  ≤ 5     ║   5    ║   0    ║ ✅ PASS                  ║
║  T4  ║  ≤ 3     ║   3    ║   0    ║ ✅ PASS                  ║
║  T5  ║  ≤ 2     ║   2    ║   0    ║ ✅ PASS                  ║
║  T6  ║  ≤ 4     ║   6    ║  +2    ║ ❌ OVER BUDGET           ║
║  T7  ║  ≤ 3     ║   3    ║   0    ║ ✅ PASS                  ║
║  T8  ║  ≤ 2     ║   1    ║  -1    ║ ✅ PASS                  ║
╚══════╩══════════╩════════╩════════╩══════════════════════════╝

VIOLATIONS (2):
  • T2 (+2 lines): Standing OCP setup requires 7 lines.
    Root cause: User must manually construct OCP settings dict before
    passing to Collocation(). Consider a Collocation.from_yaml() shorthand.
  • T6 (+2 lines): Loading a solution requires cloudpickle + os.path.expanduser +
    file open + load call (4 distinct operations). Consider a
    Collocation.load_result(path) convenience method.
```

---

## Reference Snippets (Canonical Minimum Implementations)

These are the **ideal** implementations that define the budget baselines. Any PR that forces users to write more than these should be flagged.

### T1 — Load a Model (Budget: 2 lines)
```python
from biosym.model.model import load_model
model = load_model("path/to/model.yaml")
```

### T2 — Standing OCP (Budget: 5 lines)
```python
from biosym.ocp import collocation
ocp = collocation.Collocation("examples/standing2d.yaml")
x, info = ocp.solve()
```
*(3 lines — currently under budget; budget is 5 to allow for print/timing)*

### T3 — Walking OCP (Budget: 5 lines)
```python
from biosym.ocp import collocation
ocp = collocation.Collocation("examples/walking2d.yaml")
x, info = ocp.solve(visualize=True)
```

### T4 — Enable Logging + Get DataFrame (Budget: 3 lines)
```python
ocp.enable_logging(log_interval=100)
x, info = ocp.solve()
df = ocp.iteration_logger.get_dataframe()
```

### T5 — Get Coordinate Names (Budget: 2 lines)
```python
model = load_model("path/to/model.yaml")
coord_names = model.coordinates["names"]
```

### T6 — Load Saved Solution (Budget: 4 lines)
```python
import cloudpickle
with open(os.path.expanduser("~/.biosym/walking2d.pkl"), "rb") as f:
    x, info, settings = cloudpickle.load(f)
```
*⚠️ Currently 3 lines of "plumbing" (import + expand + open). Flag if this grows.*

### T7 — Extract q Trajectory (Budget: 3 lines)
```python
import numpy as np
states_x, globals_x = x
q = np.array(states_x.states.model)
```

### T8 — Stick Figure Visualization (Budget: 2 lines)
```python
from biosym.visualization import stickfigure
stickfigure.plot_stick_figure(model, x)
```

---

## Common Violations and Their API-Level Fixes

| Violation Pattern | Root Cause | Recommended API Fix |
|-------------------|------------|---------------------|
| User calls `process_collocation_settings()` directly | Insufficient encapsulation in `Collocation.__init__` | Hide behind `Collocation` constructor entirely |
| User must `import cloudpickle` to load results | No high-level `load_result()` utility | Add `Collocation.load_result(path) -> tuple` |
| User calls `utils.x_to_states_dict()` to extract trajectory | No high-level accessor on solved OCP | Expose `ocp.solution` property post-solve |
| User must index `states.states.model` to get q | Deeply nested accessor chain | Add `ocp.get_coordinates() -> np.ndarray` |
| User calls `stickfigure.plot_stick_figure(model, x)` directly | Visualization not surfaced on `Collocation` | Add `ocp.visualize()` convenience method |

---

## Rules & Constraints

1. **Only count public API lines.** If a user must call anything from `biosym.ocp.utils`, `biosym.constraints.*` directly, or `biosym.utils.states`, that is an encapsulation failure — not a user error.
2. **Imports are free.** Import lines do not count toward the budget. The budget measures *task logic lines* only.
3. **Comments are free.** Inline documentation (`# ...`) does not count toward the budget.
4. **The budget is a ceiling, not a target.** Solutions that come in *under* budget should still be noted as wins in the report.
5. **Flag `process_collocation_settings` in user code as a critical violation.** This internal function should never appear in user-facing scripts.
