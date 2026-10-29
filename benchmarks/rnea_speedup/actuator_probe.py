"""Why is the muscle torque Jacobian 60x its forward cost?  Reverse vs forward mode and which inputs matter."""
import os, statistics, sys, time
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
model = ocp.model; consts = model.default_constants; S = ocp.initial_guess_states
cur = jax.tree_util.tree_map(lambda x: x[1:11], S); prev = jax.tree_util.tree_map(lambda x: x[0:10], S)
h = jnp.full((10,), 0.02)
print("load:", os.getloadavg(), "| q", cur.q.shape, "actuator_model", cur.actuator_model.shape)

def tau_all(s, sp, hh):
    return dynamics.calc_actuator_forces(s, model, consts, states_prev=sp, h=hh).tau

def tau_q_act(q, act, sp_act, hh, s, sp):
    s2 = s.replace(q=q, actuator_model=act)
    sp2 = sp.replace(actuator_model=sp_act)
    return tau_all(s2, sp2, hh)

rows = {}
rows["reverse mode, all inputs (as production)"] = timed(jax.jit(jax.vmap(jax.jacrev(tau_all, argnums=(0, 1, 2)), in_axes=(0, 0, 0))), (cur, prev, h))
j2 = jax.jacrev(tau_q_act, argnums=(0, 1, 2))
rows["reverse mode, only q / actuator states / prev actuator states"] = timed(
    jax.jit(jax.vmap(lambda s, sp, hh: j2(s.q, s.actuator_model, sp.actuator_model, hh, s, sp), in_axes=(0, 0, 0))), (cur, prev, h))
print(f"{'':62s} {'first':>8s} {'warm med':>10s} {'min':>9s}")
for k, (f, m, mn) in rows.items():
    print(f"{k:62s} {f:7.2f}s {m*1e3:8.2f}ms {mn*1e3:7.2f}ms")
print("load:", os.getloadavg())
