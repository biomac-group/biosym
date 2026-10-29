"""Where does the 50-node dynamics Jacobian go: RNEA+contact, or the actuator (muscle) model?"""
import os, statistics, sys, time
from functools import partial
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from biosym.constraints import dynamics
from biosym.ocp import collocation


def timed(fn, args, reps=8):
    t0 = time.perf_counter(); jax.block_until_ready(fn(*args)); first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); jax.block_until_ready(fn(*args)); ts.append(time.perf_counter() - t0)
    return first, statistics.median(ts), min(ts)


ocp = collocation.Collocation(sys.argv[1])
model = ocp.model
consts = model.default_constants
S = ocp.initial_guess_states
n = 49
cur = jax.tree_util.tree_map(lambda x: x[1:50], S)
prev = jax.tree_util.tree_map(lambda x: x[0:49], S)
h = jnp.full((n,), 0.02)
print("load average at start:", os.getloadavg())
rows = {}

full = jax.jit(jax.vmap(jax.jacobian(partial(dynamics.conf_bwd, model), argnums=(0, 1, 2)), in_axes=(0, 0, 0, None)))
rows["dynamics Jacobian, as in production (x49 nodes)"] = timed(full, (cur, prev, h, consts))

# actuator forces only: tau as a function of the node states (muscle model, incl. fibre velocity from the previous node)
def act_tau(s, sp, hh):
    return dynamics.calc_actuator_forces(s, model, consts, states_prev=sp, h=hh).tau

act_j = jax.jit(jax.vmap(jax.jacobian(act_tau, argnums=(0, 1, 2)), in_axes=(0, 0, 0)))
rows["actuator model: tau Jacobian (x49)"] = timed(act_j, (cur, prev, h))
rows["actuator model: tau value (x49)"] = timed(jax.jit(jax.vmap(act_tau, in_axes=(0, 0, 0))), (cur, prev, h))

# RNEA + fused contact only: tau given (zeros), Jacobian wrt states
def rnea_only(s, sp, hh):
    s = s.replace(qdd=(s.qd - sp.qd) / hh)
    s = dynamics._materialize(s, model)
    return model.run["rnea_contact"](s, consts)

rj = jax.jit(jax.vmap(jax.jacobian(rnea_only, argnums=(0, 1, 2)), in_axes=(0, 0, 0)))
rows["RNEA+contact only: Jacobian (x49)"] = timed(rj, (cur, prev, h))
rows["RNEA+contact only: value (x49)"] = timed(jax.jit(jax.vmap(rnea_only, in_axes=(0, 0, 0))), (cur, prev, h))

print(f"{'':52s} {'first call':>11s} {'warm med':>10s} {'warm min':>10s}")
for k, (f, m, mn) in rows.items():
    print(f"{k:52s} {f:10.2f}s {m*1e3:8.2f}ms {mn*1e3:8.2f}ms")
print("load average at end:", os.getloadavg())
