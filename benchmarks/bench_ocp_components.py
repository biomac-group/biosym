"""
Attribute an OCP's constraint/Jacobian cost to the model components that make it up.

EXPERIMENTS.md (biosym_projects/3d_simulations) records that 3D standing is
*compile-bound* -- a 9-minute `jit_evaluate_jacobian` compile for a 189-constraint
single-node problem -- but not *which part* of that Jacobian is expensive. This
script answers that by timing every stage of the dynamics constraint separately,
at the same operating point the NLP uses.

The stages are exactly the ones `biosym/constraints/dynamics.py` composes:

    calc_forces        = gc_model forward  ->  actuator_model forward
    _conf_core         = calc_forces  ->  RNEA residual (compile_eom=False)
    conf_zero/conf_bwd = _conf_core for one node
    dynamics block     = the above vmapped over nodes
                         + actuator_model.constraints/.jacobian
                         + gc_model.constraints/.jacobian
    full NLP           = every constraint block, assembled by ocp/confun.py

Every one of those is already separately callable (`model.run["rnea"]`,
`model.run["gc_model_jacobian"]`, ...), so this is pure measurement -- no library
code is involved beyond what the solve itself runs.

Two things this script does that the previous timings in EXPERIMENTS.md did not:

  * **It blocks.** JAX dispatch is asynchronous, so timing a call without
    `jax.block_until_ready` measures dispatch plus whatever earlier work happens
    to drain, not the call. That is what produced §2.3's impossible "the Jacobian
    is 50x cheaper than the constraint it differentiates".
  * **It can measure compile time honestly.** `biosym/ocp/collocation.py` turns on
    a persistent XLA cache (`~/.biosym/jax_cache`) at import, which makes the
    second run of anything look free. `--fresh-cache` redirects that to a
    throwaway directory.

Usage
-----
    uv run python benchmarks/bench_ocp_components.py \
        --config tests/collocation/walking2d.yaml --fresh-cache

    uv run python benchmarks/bench_ocp_components.py \
        --config ../biosym_projects/3d_simulations/configs/standing3d.yaml \
        --chdir ../biosym_projects/3d_simulations --fresh-cache

`--chdir` exists because collocation YAMLs carry paths relative to their own
project directory.
"""

import argparse
import os
import sys
import tempfile
import time


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", required=True, help="Collocation YAML to profile.")
    p.add_argument(
        "--chdir", default=None,
        help="Directory to run from (config paths are relative to it).",
    )
    p.add_argument("--repeats", type=int, default=20, help="Steady-state timing repeats.")
    p.add_argument("--warmup", type=int, default=3, help="Warm-up calls before timing.")
    p.add_argument(
        "--fresh-cache", action="store_true",
        help="Send XLA's persistent cache to a temp dir, so compile times are real "
             "rather than cache hits. Without this, every 'compile' column is a lie "
             "on the second and later runs.",
    )
    p.add_argument(
        "--skip-full", action="store_true",
        help="Skip the whole-NLP rows (they are the expensive ones to compile).",
    )
    return p.parse_args()


ARGS = parse_args()
if ARGS.chdir:
    os.chdir(os.path.abspath(ARGS.chdir))

# Importing collocation sets JAX_COMPILATION_CACHE_DIR and enables x64; the cache
# override below has to come after it, or it is simply overwritten.
from biosym.ocp import collocation  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from biosym.constraints import dynamics as dyn  # noqa: E402

if ARGS.fresh_cache:
    _TMP_CACHE = tempfile.mkdtemp(prefix="biosym_bench_jaxcache_")
    jax.config.update("jax_compilation_cache_dir", _TMP_CACHE)
    print(f"Fresh XLA cache: {_TMP_CACHE}")


# ----------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------

class Row:
    """One measured function: compile wall time, steady-state per-call time."""

    def __init__(self, group, label, compile_s, steady_ms, flops=None, note=""):
        self.group = group
        self.label = label
        self.compile_s = compile_s
        self.steady_ms = steady_ms
        self.flops = flops
        self.note = note


def measure(group, label, fn, *args, note="", **kwargs):
    """First call (compile + run), then `--repeats` blocking calls.

    `jax.block_until_ready` is applied to every result, including the first:
    without it the "compile" figure is dispatch time and the steady-state figure
    is meaningless.
    """
    try:
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        jax.block_until_ready(out)
        compile_s = time.perf_counter() - t0

        for _ in range(ARGS.warmup):
            jax.block_until_ready(fn(*args, **kwargs))

        t0 = time.perf_counter()
        for _ in range(ARGS.repeats):
            jax.block_until_ready(fn(*args, **kwargs))
        steady_ms = 1e3 * (time.perf_counter() - t0) / ARGS.repeats
    except Exception as exc:  # a missing component is a result, not a crash
        print(f"  [skip] {label}: {type(exc).__name__}: {exc}")
        return None

    row = Row(group, label, compile_s, steady_ms, flops=_flops(fn, args, kwargs), note=note)
    print(f"  {label:<46s} compile={compile_s:8.2f} s   steady={steady_ms:9.3f} ms/call")
    return row


def _flops(fn, args, kwargs):
    """XLA's own flop estimate, when the function is a jitted callable.

    Reported alongside wall time because a stage can be cheap to *run* and
    ruinous to *compile* (the 3D case), and flops separate the two: a large
    flop count explains runtime, a large compile with few flops points at graph
    size instead.
    """
    try:
        analysis = fn.lower(*args, **kwargs).compile().cost_analysis()
    except Exception:
        return None
    if isinstance(analysis, (list, tuple)):
        analysis = analysis[0] if analysis else None
    if not isinstance(analysis, dict):
        return None
    return analysis.get("flops")


# ----------------------------------------------------------------------
# Problem setup
# ----------------------------------------------------------------------

def build(config):
    t0 = time.perf_counter()
    ocp = collocation.Collocation(config)
    return ocp, time.perf_counter() - t0


def node_slice(states_list, i=0):
    return states_list[i]


def main():
    print(f"\n=== bench_ocp_components: {ARGS.config} ===")
    ocp, build_s = build(ARGS.config)
    model = ocp.model
    settings = ocp.settings
    nnodes = settings.get("nnodes")
    constants = model.default_constants
    states_list = ocp.initial_guess_states
    globals_ = ocp.initial_guess_globals if nnodes > 1 else None

    print(f"\nmodel:      {getattr(model, 'name', '?')}")
    print(f"coordinates {model.coordinates.n} | actuators "
          f"{model.actuator_model.get_n_actuators() if model.actuator_model else 0} | "
          f"contact states {model.default_states.gc_model.shape[0]}")
    print(f"nnodes      {nnodes} | constraints {ocp.constraints.ncon} | "
          f"variables {len(ocp.x0)}")
    print(f"compile_eom {getattr(model, 'compile_eom', True)} "
          f"(False -> RNEA residual, True -> SymPy mass_matrix/forcing)")
    print(f"build+setup {build_s:.1f} s\n")

    s0 = dyn._materialize(node_slice(states_list, 0), model)
    rows = []

    # -- stage 1: the two forward passes that calc_forces runs ---------------
    print("[forward passes]")
    rows.append(measure("forward", "gc_model (contact forces)",
                        model.run["gc_model"], s0, constants))
    rows.append(measure("forward", "gc_model jacobian",
                        model.run["gc_model_jacobian"], s0, constants))
    rows.append(measure("forward", "actuator_model (internal forces)",
                        model.run["actuator_model"], s0, constants))
    rows.append(measure("forward", "actuator_model jacobian",
                        model.run["actuator_model_jacobian"], s0, constants))

    # -- stage 2: the dynamics residual itself -------------------------------
    print("\n[dynamics residual]")
    if getattr(model, "compile_eom", True):
        rows.append(measure("residual", "mass_matrix", model.run["mass_matrix"], s0, constants))
        rows.append(measure("residual", "forcing", model.run["forcing"], s0, constants))
    else:
        rows.append(measure("residual", "rnea", model.run["rnea"], s0, constants))
        rows.append(measure("residual", "rnea jacobian", model.run["rnea_jacobian"], s0, constants))

    # -- stage 3: composed stages, one node ----------------------------------
    print("\n[composed, single node]")
    calc_forces = jax.jit(lambda s, c: dyn.calc_forces(s, model, c))
    calc_forces_jac = jax.jit(jax.jacobian(lambda s, c: dyn.calc_forces(s, model, c)))
    rows.append(measure("node", "calc_forces (gc + actuators)", calc_forces, s0, constants))
    rows.append(measure("node", "calc_forces jacobian", calc_forces_jac, s0, constants))

    conf_zero = jax.jit(lambda s, c: dyn.conf_zero(model, s, c))
    conf_zero_jac = jax.jit(jax.jacobian(lambda s, c: dyn.conf_zero(model, s, c)))
    rows.append(measure("node", "conf_zero (forces + residual)", conf_zero, s0, constants))
    rows.append(measure("node", "conf_zero jacobian  <-- the node Jacobian",
                        conf_zero_jac, s0, constants))

    if nnodes > 1:
        s1 = dyn._materialize(node_slice(states_list, 1), model)
        h = float(np.asarray(globals_.dur) / max(settings.get("nnodes_dur", nnodes) - 1, 1))
        conf_bwd = jax.jit(lambda s, sp, hh, c: dyn.conf_bwd(model, s, sp, hh, c))
        conf_bwd_jac = jax.jit(
            jax.jacobian(lambda s, sp, hh, c: dyn.conf_bwd(model, s, sp, hh, c), argnums=(0, 1, 2))
        )
        rows.append(measure("node", "conf_bwd (backward-Euler node)", conf_bwd, s1, s0, h, constants))
        rows.append(measure("node", "conf_bwd jacobian  <-- the node Jacobian",
                            conf_bwd_jac, s1, s0, h, constants))

    # -- stage 4: the extra constraint blocks the actuators/contact add -------
    print("\n[actuator / contact constraint blocks]")
    act = model.actuator_model
    if act is not None and act.get_n_constraints(model, settings) > 0:
        act_con = jax.jit(lambda sl, g: act.constraints((sl, g), constants, model, settings))
        act_jac = jax.jit(lambda sl, g: act.jacobian((sl, g), constants, model, settings))
        rows.append(measure("blocks", f"actuator constraints ({act.get_n_constraints(model, settings)})",
                            act_con, states_list, globals_))
        rows.append(measure("blocks", "actuator constraint jacobian", act_jac, states_list, globals_))
    else:
        print("  (actuator model contributes no constraints)")

    gc = model.gc_model
    if gc is not None and gc.get_n_constraints(model, settings) > 0:
        gc_con = jax.jit(lambda sl, g: gc.constraints((sl, g), constants, model, settings))
        gc_jac = jax.jit(lambda sl, g: gc.jacobian((sl, g), constants, model, settings))
        rows.append(measure("blocks", f"gc constraints ({gc.get_n_constraints(model, settings)})",
                            gc_con, states_list, globals_))
        rows.append(measure("blocks", "gc constraint jacobian", gc_jac, states_list, globals_))
    else:
        print("  (contact model contributes no constraints)")

    # -- stage 5: whole constraint blocks and the whole NLP -------------------
    if not ARGS.skip_full:
        print("\n[whole blocks / whole NLP]")
        for con in ocp.constraints._constraints:
            name = con._get_info().get("name")
            rows.append(measure("whole", f"{name}: confun (all nodes)",
                                con.get_confun(), states_list, globals_))
            rows.append(measure("whole", f"{name}: jacobian (all nodes)",
                                con.get_jacobian(), states_list, globals_))

        rows.append(measure("nlp", "constraints.confun", ocp.constraints.confun, states_list, globals_))
        rows.append(measure("nlp", "constraints.jacobian (COO)", ocp.constraints.jacobian, states_list, globals_))
        rows.append(measure("nlp", "problem._compiled_jacobian (IPOPT path)",
                            ocp.problem._compiled_jacobian, states_list, globals_))
        rows.append(measure("nlp", "objective.objfun", ocp.objective.objfun, states_list, globals_))
        rows.append(measure("nlp", "objective.gradfun", ocp.objective.gradfun, states_list, globals_))

        # What IPOPT actually pays per call: a flat numpy x in, a numpy array
        # out, including CyIpoptProblem's own glue (x_to_states_dict, the
        # array_equal cache check, and the device->host transfer of the result).
        # The rows above measure only the JAX side; the difference between the
        # two is the Python overhead, and it is the only way to reconcile these
        # timings with IPOPT's "total CPU secs in NLP function evaluations".
        print("\n[IPOPT-facing (flat numpy x, includes python glue)]")
        x0 = np.asarray(ocp.x0)
        for label, fn in (
            ("problem.constraints(x)", ocp.problem.constraints),
            ("problem.jacobian(x)", ocp.problem.jacobian),
            ("problem.objective(x)", ocp.problem.objective),
            ("problem.gradient(x)", ocp.problem.gradient),
        ):
            rows.append(measure("ipopt", label, lambda f=fn: np.asarray(f(x0))))

    report(rows, ocp, build_s)


def report(rows, ocp, build_s):
    rows = [r for r in rows if r is not None]
    print("\n\n=== summary ===")
    print(f"{'stage':<46s} {'compile [s]':>12s} {'steady [ms]':>12s} {'Gflop':>9s}")
    print("-" * 84)
    last_group = None
    for r in rows:
        if r.group != last_group:
            print(f"-- {r.group}")
            last_group = r.group
        gf = f"{r.flops / 1e9:9.3f}" if r.flops else " " * 9
        print(f"{r.label:<46s} {r.compile_s:12.2f} {r.steady_ms:12.3f} {gf}")

    # Sum-of-parts against the composed node Jacobian. These will not match
    # exactly -- XLA fuses across the stage boundaries and the jacobian of a
    # composition is not the sum of the stages' jacobians -- so the point is the
    # ratio, not the residual: it says how much of the cost is attributable to a
    # named stage versus to the composition itself.
    def get(label):
        for r in rows:
            if r.label.startswith(label):
                return r
        return None

    whole = get("conf_bwd jacobian") or get("conf_zero jacobian")
    parts = [get("gc_model jacobian"), get("actuator_model jacobian"),
             get("rnea jacobian") or get("mass_matrix")]
    parts = [p for p in parts if p is not None]
    if whole is not None and parts:
        print("\n-- attribution of the per-node Jacobian")
        sum_compile = sum(p.compile_s for p in parts)
        sum_steady = sum(p.steady_ms for p in parts)
        for p in parts:
            print(f"{p.label:<46s} {100 * p.compile_s / whole.compile_s:6.1f}% of compile"
                  f"   {100 * p.steady_ms / whole.steady_ms:6.1f}% of runtime")
        print(f"{'sum of parts':<46s} {100 * sum_compile / whole.compile_s:6.1f}% of compile"
              f"   {100 * sum_steady / whole.steady_ms:6.1f}% of runtime")
        print(f"{'composed node jacobian (100% reference)':<46s} "
              f"{whole.compile_s:.2f} s compile, {whole.steady_ms:.3f} ms/call")

    print(f"\nbuild + setup: {build_s:.1f} s")
    print("Note: shares are attribution, not a decomposition -- XLA fuses across "
          "stage boundaries, so the parts need not sum to the whole.")
    print("Note: the 'compile' column is ~0 for constraints.jacobian and "
          "problem._compiled_jacobian -- CyIpoptProblem.jacobianstructure() already "
          "compiled both during setup, so their real compile cost is inside the "
          f"{build_s:.0f} s build+setup figure, not in their row.")


if __name__ == "__main__":
    sys.exit(main())
