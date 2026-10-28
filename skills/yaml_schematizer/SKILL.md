# Skill: yaml-schematizer
# description: Validates YAML files against a strict schema to prevent silent failure of misspelled boundary settings (like 'tollerance' instead of 'tolerance').

## Overview

The **yaml-schematizer** skill validates `biosym` OCP configuration YAML files against a strict, authoritative schema. It catches typos in key names (e.g., `tollerance`, `discretisation`), wrong value types (e.g., passing a string where a float is required), unknown keys silently ignored by the parser, and missing required fields — all *before* the file is passed to `Collocation()` where they would cause cryptic runtime errors or, worse, silent misbehaviour.

---

## When to Use This Skill

Use this skill when:
- A user reports that their OCP is not converging and their YAML "looks correct."
- Reviewing a new YAML configuration file added to `examples/` or `tests/`.
- Adding a new YAML key to the schema (after an API addition) — re-run to confirm the schema itself is consistent.
- Any time a setting silently has no effect (the classic symptom of a misspelled key).

---

## The Authoritative Schema

The following schema covers all valid top-level keys in a `biosym` collocation YAML file. It is derived from `process_collocation_settings()` in `biosym/ocp/collocation.py` and the registered objectives/constraints in `biosym/objectives/__init__.py` and `biosym/constraints/__init__.py`.

### Known-Good Key Registry

```yaml
# ── Top-level ────────────────────────────────────────────────────────────────
collocation:                        # REQUIRED. Root wrapper key.
  name: <str>                       # Optional. Human-readable name for the config.
  description: <str>                # Optional. Human-readable description.

  # ── settings ───────────────────────────────────────────────────────────────
  settings:                         # REQUIRED block.
    model: <str>                    # REQUIRED. Path to the model YAML file.
    nnodes: <int>                   # REQUIRED. Number of collocation nodes (≥ 1).
    tol: <float>                    # Optional. IPOPT primary tolerance (default: 1e-5).
    acceptable_tol: <float>         # Optional. IPOPT acceptable tolerance.
    acceptable_dual_inf_tol: <float># Optional. Acceptable dual infeasibility tolerance.
    acceptable_constr_viol_tol: <float> # Optional.
    constr_viol_tol: <float>        # Optional. Constraint violation tolerance (default: 1).
    dual_inf_tol: <float>           # Optional. Dual infeasibility tolerance (default: 1).
    max_iter: <int>                 # Optional. Max IPOPT iterations (default: 1000).
    enable_logging: <bool>          # Optional. Auto-enable iteration logging (default: false).
    iteration_log_interval: <int>   # Optional. Logging interval (default: 100).
    launch_dashboard: <bool>        # Optional. Launch real-time Dash dashboard (default: true).
    dashboard_port: <int>           # Optional. Dash server port (default: 8050).

    output:                         # Optional block.
      file: <str>                   # Path for saving solution .pkl (e.g., ~/.biosym/result.pkl).

    discretization:                 # REQUIRED when nnodes > 1.
      type: euler | rk4             # REQUIRED. Integration type. Only 'euler' is implemented.
      args:                         # Optional sub-block.
        mode: forward | backward    # Optional. Euler direction (default: backward).
        vars: q | FK                # Optional. Variable to discretize (default: q).
        weight: <float>             # Optional. Scaling weight for discretization constraint.
        adaptive_h: <bool>          # Optional. Use adaptive time-step (default: false).

  # ── objectives ─────────────────────────────────────────────────────────────
  objectives:                       # REQUIRED list (can be empty []).
    - name: <objective_name>        # REQUIRED. One of the registered objective names below.
      weight: <float>               # REQUIRED. Scalar weight applied to this objective.
      args:                         # Optional. Dict of objective-specific arguments.
        exponent: <int|float>       # Used by: effort_term, torque_term, acceleration_term.
        # (other args are objective-specific — see each objective module)

  # ── constraints ────────────────────────────────────────────────────────────
  constraints:                      # REQUIRED list (can be empty []).
    - name: <constraint_name>       # REQUIRED. One of the registered constraint names below.
      weight: <float|str>           # REQUIRED. Scalar or formula string (e.g., "1/BW").
      args:                         # Optional. Dict of constraint-specific arguments.
        symmetry: <bool>            # Used by: periodicity.
        exclude: [<int>, ...]       # Used by: periodicity. List of coordinate indices to exclude.

  # ── initial_guess ──────────────────────────────────────────────────────────
  initial_guess:                    # Optional block.
    type: random | default | mid | from_file  # REQUIRED if block present.
    file: <str>                     # REQUIRED when type == from_file.
    seed: <int>                     # Optional. Random seed when type == random.

  # ── bounds ─────────────────────────────────────────────────────────────────
  bounds:                           # REQUIRED block.
    from_model: <bool>              # Optional. Use model default bounds (default: true).
    start_at_origin: <bool>         # Optional. Fix first coordinate to 0.
    dur: [<float>, <float>] | <float>  # REQUIRED when nnodes > 1. [min, max] or fixed value.
    speed: [<float>, <float>] | <float> # REQUIRED when nnodes > 1. [min, max] or fixed value.
```

### Registered Objective Names

```
effort_term          torque_term         acceleration_term
jerk_term            track_angles        track_grf
track_markers
```

### Registered Constraint Names

```
dynamics             ground_contact      actuators
periodicity          discretization*     speed*
adaptive_h*
```
> \* These are injected automatically by `process_collocation_settings()` when `nnodes > 1`. **Do not declare them manually** in the YAML — this will cause duplicate constraint registration.

---

## Common Typo / Mistake Dictionary

The following table enumerates observed and anticipated misspellings and incorrect key placements. Check each incoming YAML against this list:

| ❌ Wrong Key | ✅ Correct Key | Category | Risk Level |
|-------------|---------------|----------|------------|
| `tollerance` | `tol` | Settings | 🔴 High — silently ignored |
| `tolerance` | `tol` | Settings | 🔴 High — silently ignored |
| `n_nodes` | `nnodes` | Settings | 🔴 High — raises ValueError |
| `num_nodes` | `nnodes` | Settings | 🔴 High — raises ValueError |
| `discretisation` | `discretization` | Settings | 🔴 High — silently ignored |
| `discretization.mode` | `discretization.args.mode` | Settings | 🟡 Medium — falls back to default |
| `discretization.weight` | `discretization.args.weight` | Settings | 🟡 Medium — falls back to default |
| `adaptive` | `adaptive_h` | Discretization args | 🟡 Medium — silently ignored |
| `max_iterations` | `max_iter` | Settings | 🟡 Medium — silently ignored |
| `constr_tol` | `constr_viol_tol` | Settings | 🟡 Medium — silently ignored |
| `dual_tol` | `dual_inf_tol` | Settings | 🟡 Medium — silently ignored |
| `output_file` | `output.file` | Settings | 🔴 High — no output saved silently |
| `initial_guess.from_file` | `initial_guess.type: from_file` | Initial guess | 🔴 High — wrong type key |
| `bounds.duration` | `bounds.dur` | Bounds | 🔴 High — raises ValueError |
| `bounds.velocity` | `bounds.speed` | Bounds | 🔴 High — raises ValueError |
| `bounds.start_origin` | `bounds.start_at_origin` | Bounds | 🟡 Medium — silently ignored |
| `objective.weights` | `weight` (singular) | Objectives | 🔴 High — raises KeyError |
| `constraint.weights` | `weight` (singular) | Constraints | 🔴 High — raises KeyError |
| `effort` | `effort_term` | Objective name | 🔴 High — unknown objective |
| `torque` | `torque_term` | Objective name | 🔴 High — unknown objective |
| `jerk` | `jerk_term` | Objective name | 🔴 High — unknown objective |
| `ground_forces` | `ground_contact` | Constraint name | 🔴 High — unknown constraint |
| `contact` | `ground_contact` | Constraint name | 🔴 High — unknown constraint |
| `actuator` | `actuators` | Constraint name | 🟡 Medium — unknown constraint |
| `dynamic` | `dynamics` | Constraint name | 🔴 High — unknown constraint |
| `periodic` | `periodicity` | Constraint name | 🔴 High — unknown constraint |

---

## Step-by-Step Validation Workflow

### Step 1 — Load and Parse the YAML File

```python
import yaml
import os

def load_yaml_config(filepath: str) -> dict:
    """Load a biosym OCP YAML config."""
    with open(filepath, "r") as f:
        raw = yaml.safe_load(f)
    if "collocation" not in raw:
        raise ValueError(
            f"[yaml-schematizer] Missing top-level 'collocation' key in {filepath}.\n"
            f"  Did you mean: collocation: {{ ... }} ?"
        )
    return raw["collocation"]
```

### Step 2 — Check Required Keys Are Present

```python
REQUIRED_TOP_LEVEL = {"settings", "objectives", "constraints", "bounds"}
REQUIRED_SETTINGS   = {"model", "nnodes"}
REQUIRED_BOUNDS_WHEN_MULTI_NODE = {"dur", "speed"}

def check_required_keys(cfg: dict, filepath: str) -> list[str]:
    """Return a list of error messages for any missing required keys."""
    errors = []

    for key in REQUIRED_TOP_LEVEL:
        if key not in cfg:
            errors.append(
                f"🔴 MISSING required key: 'collocation.{key}' in {filepath}"
            )

    settings = cfg.get("settings", {})
    for key in REQUIRED_SETTINGS:
        if key not in settings:
            errors.append(
                f"🔴 MISSING required settings key: 'collocation.settings.{key}' in {filepath}"
            )

    nnodes = settings.get("nnodes", 1)
    if nnodes > 1:
        bounds = cfg.get("bounds", {})
        for key in REQUIRED_BOUNDS_WHEN_MULTI_NODE:
            if key not in bounds:
                errors.append(
                    f"🔴 MISSING bounds key: 'collocation.bounds.{key}' "
                    f"(required when nnodes={nnodes} > 1) in {filepath}"
                )
        if "discretization" not in settings:
            errors.append(
                f"🔴 MISSING: 'collocation.settings.discretization' "
                f"(required when nnodes={nnodes} > 1) in {filepath}"
            )

    return errors
```

### Step 3 — Check for Unknown / Misspelled Keys

```python
KNOWN_SETTINGS_KEYS = {
    "model", "nnodes", "tol", "acceptable_tol", "acceptable_dual_inf_tol",
    "acceptable_constr_viol_tol", "constr_viol_tol", "dual_inf_tol",
    "max_iter", "enable_logging", "iteration_log_interval", "launch_dashboard",
    "dashboard_port", "output", "discretization",
}

KNOWN_DISCRETIZATION_KEYS = {"type", "args"}
KNOWN_DISCRETIZATION_ARGS  = {"mode", "vars", "weight", "adaptive_h"}
KNOWN_BOUNDS_KEYS          = {"from_model", "start_at_origin", "dur", "speed"}
KNOWN_INITIAL_GUESS_KEYS   = {"type", "file", "seed"}
KNOWN_OBJECTIVE_KEYS       = {"name", "weight", "args"}
KNOWN_CONSTRAINT_KEYS      = {"name", "weight", "args"}

VALID_OBJECTIVE_NAMES  = {
    "effort_term", "torque_term", "acceleration_term",
    "jerk_term", "track_angles", "track_grf", "track_markers",
}
VALID_CONSTRAINT_NAMES = {
    "dynamics", "ground_contact", "actuators", "periodicity",
    # Note: discretization, speed, adaptive_h are auto-injected — warn if manually declared
}
AUTO_INJECTED_CONSTRAINTS = {"discretization", "speed", "adaptive_h"}

TYPO_HINTS = {
    # common misspellings → correct key
    "tollerance": "tol", "tolerance": "tol", "n_nodes": "nnodes",
    "num_nodes": "nnodes", "discretisation": "discretization",
    "max_iterations": "max_iter", "constr_tol": "constr_viol_tol",
    "dual_tol": "dual_inf_tol", "output_file": "output.file",
    "duration": "dur", "velocity": "speed", "start_origin": "start_at_origin",
    # objective name typos
    "effort": "effort_term", "torque": "torque_term", "jerk": "jerk_term",
    "acceleration": "acceleration_term",
    # constraint name typos
    "ground_forces": "ground_contact", "contact": "ground_contact",
    "actuator": "actuators", "dynamic": "dynamics", "periodic": "periodicity",
}

def check_unknown_keys(cfg: dict, filepath: str) -> list[str]:
    """Return warnings for unrecognised keys that will be silently ignored."""
    warnings = []

    def _check_dict(d: dict, known: set, context: str):
        for key in d:
            if key in TYPO_HINTS:
                warnings.append(
                    f"🔴 TYPO in '{context}.{key}': "
                    f"Did you mean '{TYPO_HINTS[key]}'? "
                    f"This key is silently ignored. [{filepath}]"
                )
            elif key not in known:
                warnings.append(
                    f"🟡 UNKNOWN key '{context}.{key}': "
                    f"Not a recognised biosym setting — will be silently ignored. [{filepath}]"
                )

    settings = cfg.get("settings", {})
    _check_dict(settings, KNOWN_SETTINGS_KEYS, "collocation.settings")

    disc = settings.get("discretization", {})
    _check_dict(disc, KNOWN_DISCRETIZATION_KEYS, "collocation.settings.discretization")
    disc_args = disc.get("args", {})
    if isinstance(disc_args, dict):
        _check_dict(disc_args, KNOWN_DISCRETIZATION_ARGS, "collocation.settings.discretization.args")

    bounds = cfg.get("bounds", {})
    _check_dict(bounds, KNOWN_BOUNDS_KEYS, "collocation.bounds")

    ig = cfg.get("initial_guess", {})
    if ig:
        _check_dict(ig, KNOWN_INITIAL_GUESS_KEYS, "collocation.initial_guess")

    for i, obj in enumerate(cfg.get("objectives", [])):
        _check_dict(obj, KNOWN_OBJECTIVE_KEYS, f"collocation.objectives[{i}]")
        name = obj.get("name", "")
        if name in TYPO_HINTS:
            warnings.append(
                f"🔴 TYPO in objective name '{name}': "
                f"Did you mean '{TYPO_HINTS[name]}'? [{filepath}]"
            )
        elif name not in VALID_OBJECTIVE_NAMES:
            warnings.append(
                f"🔴 UNKNOWN objective name '{name}': "
                f"Valid names are: {sorted(VALID_OBJECTIVE_NAMES)}. [{filepath}]"
            )

    for i, con in enumerate(cfg.get("constraints", [])):
        _check_dict(con, KNOWN_CONSTRAINT_KEYS, f"collocation.constraints[{i}]")
        name = con.get("name", "")
        if name in AUTO_INJECTED_CONSTRAINTS:
            warnings.append(
                f"🟡 MANUALLY DECLARED auto-injected constraint '{name}': "
                f"This is injected automatically by biosym when nnodes > 1. "
                f"Manual declaration causes duplicate registration. [{filepath}]"
            )
        elif name in TYPO_HINTS:
            warnings.append(
                f"🔴 TYPO in constraint name '{name}': "
                f"Did you mean '{TYPO_HINTS[name]}'? [{filepath}]"
            )
        elif name not in VALID_CONSTRAINT_NAMES:
            warnings.append(
                f"🔴 UNKNOWN constraint name '{name}': "
                f"Valid names are: {sorted(VALID_CONSTRAINT_NAMES)}. [{filepath}]"
            )

    return warnings
```

### Step 4 — Check Value Types

```python
def check_value_types(cfg: dict, filepath: str) -> list[str]:
    """Return errors for keys whose values have the wrong type."""
    errors = []
    settings = cfg.get("settings", {})

    def _assert_type(val, expected_type, key):
        if val is not None and not isinstance(val, expected_type):
            errors.append(
                f"🔴 TYPE ERROR at '{key}': expected {expected_type.__name__}, "
                f"got {type(val).__name__} (value: {val!r}). [{filepath}]"
            )

    _assert_type(settings.get("nnodes"),    int,   "collocation.settings.nnodes")
    _assert_type(settings.get("max_iter"),  int,   "collocation.settings.max_iter")
    _assert_type(settings.get("tol"),       float, "collocation.settings.tol")
    _assert_type(settings.get("constr_viol_tol"), float, "collocation.settings.constr_viol_tol")
    _assert_type(settings.get("dual_inf_tol"),    float, "collocation.settings.dual_inf_tol")
    _assert_type(settings.get("enable_logging"),  bool,  "collocation.settings.enable_logging")
    _assert_type(settings.get("launch_dashboard"), bool, "collocation.settings.launch_dashboard")

    disc_args = settings.get("discretization", {}).get("args", {})
    if isinstance(disc_args, dict):
        _assert_type(disc_args.get("adaptive_h"), bool, "collocation.settings.discretization.args.adaptive_h")
        _assert_type(disc_args.get("weight"),     (int, float), "collocation.settings.discretization.args.weight")

    bounds = cfg.get("bounds", {})
    for key in ("dur", "speed"):
        val = bounds.get(key)
        if val is not None:
            if not isinstance(val, (int, float, list)):
                errors.append(
                    f"🔴 TYPE ERROR at 'collocation.bounds.{key}': "
                    f"expected float or [float, float], got {type(val).__name__}. [{filepath}]"
                )
            elif isinstance(val, list) and len(val) != 2:
                errors.append(
                    f"🔴 VALUE ERROR at 'collocation.bounds.{key}': "
                    f"list must have exactly 2 elements [min, max], got {len(val)}. [{filepath}]"
                )

    for i, obj in enumerate(cfg.get("objectives", [])):
        if "weight" not in obj:
            errors.append(
                f"🔴 MISSING 'weight' in collocation.objectives[{i}] "
                f"(name: {obj.get('name', '?')}). [{filepath}]"
            )

    for i, con in enumerate(cfg.get("constraints", [])):
        if "weight" not in con:
            errors.append(
                f"🔴 MISSING 'weight' in collocation.constraints[{i}] "
                f"(name: {con.get('name', '?')}). [{filepath}]"
            )

    return errors
```

### Step 5 — Run Full Validation and Report

```python
def validate_yaml(filepath: str) -> bool:
    """
    Run full schema validation on a biosym collocation YAML file.

    Returns True if the file is valid, False if any errors were found.
    """
    print(f"\n{'═' * 60}")
    print(f"  yaml-schematizer: Validating {os.path.basename(filepath)}")
    print(f"{'═' * 60}")

    try:
        cfg = load_yaml_config(filepath)
    except Exception as e:
        print(f"🔴 PARSE ERROR: {e}")
        return False

    all_messages = []
    all_messages += check_required_keys(cfg, filepath)
    all_messages += check_unknown_keys(cfg, filepath)
    all_messages += check_value_types(cfg, filepath)

    errors   = [m for m in all_messages if m.startswith("🔴")]
    warnings = [m for m in all_messages if m.startswith("🟡")]

    if errors:
        print(f"\n  ❌ {len(errors)} ERROR(S) FOUND:\n")
        for msg in errors:
            print(f"    {msg}")
    if warnings:
        print(f"\n  ⚠️  {len(warnings)} WARNING(S):\n")
        for msg in warnings:
            print(f"    {msg}")
    if not all_messages:
        print(f"  ✅ VALID — No schema violations found.")

    print(f"\n{'═' * 60}\n")
    return len(errors) == 0


# ── CLI entrypoint ────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m yaml_schematizer <path/to/config.yaml> [...]")
        sys.exit(1)
    all_valid = True
    for path in sys.argv[1:]:
        if not validate_yaml(path):
            all_valid = False
    sys.exit(0 if all_valid else 1)
```

---

## Usage Examples

### Validate a Single File

```bash
python -c "
from biosym.skills.yaml_schematizer import validate_yaml
validate_yaml('examples/walking2d.yaml')
"
```

### Validate All YAML Files in a PR Diff

```bash
# Get all changed YAML files in the current PR
git diff --name-only origin/main...HEAD -- '*.yaml' | while read f; do
    python -c "from biosym.skills.yaml_schematizer import validate_yaml; validate_yaml('$f')" || exit 1
done
```

### Validate All Example Configs

```bash
find examples/ tests/ -name "*.yaml" | while read f; do
    python -c "from biosym.skills.yaml_schematizer import validate_yaml; validate_yaml('$f')"
done
```

---

## Schema Maintenance

When a new key is added to `process_collocation_settings()`, or a new objective/constraint module is added to `biosym/objectives/` or `biosym/constraints/`, update this skill's schema immediately:

1. Add the new key to the appropriate `KNOWN_*_KEYS` set.
2. Add new objective/constraint names to `VALID_OBJECTIVE_NAMES` / `VALID_CONSTRAINT_NAMES`.
3. Add anticipated misspellings to `TYPO_HINTS`.
4. Update the **Authoritative Schema** YAML block at the top of this skill.

> **Rule**: The schema in this skill is the single source of truth for what constitutes a valid `biosym` YAML config. It must be kept in sync with `process_collocation_settings()` in `collocation.py`.
