"""Per-call cost of the pieces of an IPOPT iteration, on a full 50-node OCP.

    uv run python scratch/rnea/ocp_bench.py CONFIG.yaml [--reps N] [--label NAME]
"""
import argparse, os, statistics, sys, time
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from biosym.ocp import collocation


def timed(fn, reps):
    t0 = time.perf_counter(); jax.block_until_ready(fn()); first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); jax.block_until_ready(fn()); ts.append(time.perf_counter() - t0)
    return first, statistics.median(ts), min(ts)


ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--label", default="")
a = ap.parse_args()
print("load average at start:", os.getloadavg())
ocp = collocation.Collocation(a.config)
s, g = ocp.initial_guess_states, ocp.initial_guess_globals
x0 = np.asarray(ocp.x0)
rows = {}
rows["constraints: all (confun)"] = timed(lambda: ocp.constraints.confun(s, g), a.reps)
rows["constraints: all Jacobian (COO)"] = timed(lambda: ocp.constraints.jacobian(s, g), a.reps)
for i, c in enumerate(ocp.constraints._constraints):
    nm = c._get_info().get("name")
    rows[f"  constraint {nm}: value"] = timed(lambda f=ocp.constraints.constraint_functions[i]: f(s, g), a.reps)
    rows[f"  constraint {nm}: Jacobian"] = timed(lambda f=ocp.constraints.jacobian_functions[i]: f(s, g), a.reps)
rows["objective: objfun"] = timed(lambda: ocp.objective.objfun(s, g), a.reps)
rows["objective: gradfun"] = timed(lambda: ocp.objective.gradfun(s, g), a.reps)
rows["problem.constraints(x) [+glue]"] = timed(lambda: np.asarray(ocp.problem.constraints(x0)), a.reps)
rows["problem.jacobian(x) [+glue]"] = timed(lambda: np.asarray(ocp.problem.jacobian(x0)), a.reps)
rows["problem.objective(x) [+glue]"] = timed(lambda: float(ocp.problem.objective(x0)), a.reps)
rows["problem.gradient(x) [+glue]"] = timed(lambda: np.asarray(ocp.problem.gradient(x0)), a.reps)
print(f"\n== {a.label or a.config}  (nodes {ocp.settings['nnodes']}, variables {len(x0)}) ==")
print(f"{'':44s} {'first call':>11s} {'warm med':>10s} {'warm min':>10s}")
for k, (f, m, n) in rows.items():
    print(f"{k:44s} {f:10.2f}s {m*1e3:8.2f}ms {n*1e3:8.2f}ms")
tot = sum(rows[k][1] for k in rows if k.startswith("problem."))
print(f"sum of the four problem-level calls (one each): {tot*1e3:.1f} ms; load at end: {os.getloadavg()}")
