"""Muscle torque Jacobian: default autodiff vs the analytic custom_jvp (BIOSYM_FAST_MUSCLE_JACOBIAN).

Run once per setting, from the repository root, one process at a time:

    env -u PYTHONPATH BIOSYM_FAST_MUSCLE_JACOBIAN=0 python benchmarks/rnea_speedup/muscle_jacobian_bench.py CONFIG --label off --save off.npz
    env -u PYTHONPATH BIOSYM_FAST_MUSCLE_JACOBIAN=1 python benchmarks/rnea_speedup/muscle_jacobian_bench.py CONFIG --label on  --save on.npz --compare off.npz

Times (warm median of --reps calls): the muscle torque Jacobian and value for 49 nodes, the full
dynamics Jacobian for 49 nodes, and one problem-level round of constraints / Jacobian / objective /
gradient on the full OCP. --save stores the whole constraint Jacobian and values at the initial
guess; --compare checks them against an earlier run.
"""
import argparse
import os
import statistics
import time
from functools import partial

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from biosym.constraints import dynamics
from biosym.model.actuators.actuator_models.millard2012 import Millard2012
from biosym.ocp import collocation


def timed(fn, reps):
    t0 = time.perf_counter()
    jax.block_until_ready(fn())
    first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t0)
    return first, statistics.median(ts), min(ts), max(ts)


ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--label", default="")
ap.add_argument("--save")
ap.add_argument("--compare")
a = ap.parse_args()

print("load average at start:", os.getloadavg())
ocp = collocation.Collocation(a.config)
model, consts = ocp.model, ocp.model.default_constants
members = getattr(model.actuator_model, "models", [model.actuator_model])
muscle = next(m for m in members if hasattr(m, "muscle_equations"))
print(f"fast torque Jacobian enabled: {muscle._fast_torque_enabled()}  ({type(muscle).__name__}, {muscle.n_actuators} muscles)")

S, G = ocp.initial_guess_states, ocp.initial_guess_globals
n = 49
cur = jax.tree_util.tree_map(lambda x: x[1:50], S)
prev = jax.tree_util.tree_map(lambda x: x[0:49], S)
h = jnp.full((n,), 0.02)


def act_tau(s, sp, hh):
    return dynamics.calc_actuator_forces(s, model, consts, states_prev=sp, h=hh).tau


act_j = jax.jit(jax.vmap(jax.jacobian(act_tau, argnums=(0, 1, 2)), in_axes=(0, 0, 0)))
act_v = jax.jit(jax.vmap(act_tau, in_axes=(0, 0, 0)))
full = jax.jit(jax.vmap(jax.jacobian(partial(dynamics.conf_bwd, model), argnums=(0, 1, 2)), in_axes=(0, 0, 0, None)))
x0 = np.asarray(ocp.x0)

rows = {
    "muscle torque: value (x49)": timed(lambda: act_v(cur, prev, h), a.reps),
    "muscle torque: Jacobian (x49)": timed(lambda: act_j(cur, prev, h), a.reps),
    "dynamics Jacobian, as in production (x49)": timed(lambda: full(cur, prev, h, consts), a.reps),
    "constraints: all Jacobian (COO)": timed(lambda: ocp.constraints.jacobian(S, G), a.reps),
    "problem.constraints(x) [+glue]": timed(lambda: np.asarray(ocp.problem.constraints(x0)), a.reps),
    "problem.jacobian(x) [+glue]": timed(lambda: np.asarray(ocp.problem.jacobian(x0)), a.reps),
    "problem.objective(x) [+glue]": timed(lambda: float(ocp.problem.objective(x0)), a.reps),
    "problem.gradient(x) [+glue]": timed(lambda: np.asarray(ocp.problem.gradient(x0)), a.reps),
}
print(f"\n== {a.label}  ==")
print(f"{'':46s} {'first':>8s} {'median':>10s} {'min':>9s} {'max':>9s}")
for k, (f, m, mn, mx) in rows.items():
    print(f"{k:46s} {f:7.2f}s {m*1e3:8.2f}ms {mn*1e3:7.2f}ms {mx*1e3:7.2f}ms")
round_ms = sum(rows[k][1] for k in rows if k.startswith("problem.")) * 1e3
print(f"one round of the four problem-level calls: {round_ms:.1f} ms; load at end: {os.getloadavg()}")

jac = np.asarray(ocp.problem.jacobian(x0))
con = np.asarray(ocp.problem.constraints(x0))
dyn_jac = np.asarray(jax.tree_util.tree_leaves(act_j(cur, prev, h))[0])
if a.save:
    np.savez(a.save, jac=jac, con=con, act_jac_q=dyn_jac)
if a.compare:
    ref = np.load(a.compare)
    for key, val in (("jac", jac), ("con", con), ("act_jac_q", dyn_jac)):
        err = np.max(np.abs(val - ref[key]))
        scale = max(np.max(np.abs(ref[key])), 1e-300)
        print(f"compare {key:10s}: max |diff| = {err:.3e}  (max |ref| = {scale:.3e}, relative {err/scale:.2e})")
