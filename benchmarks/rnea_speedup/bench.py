"""
Timing of the RNEA kernel, its Jacobian and the per-node dynamics-constraint Jacobian.

    uv run python scratch/rnea/bench.py MODEL.yaml [--label NAME] [--reps 15] [--mode batched|analytic|both]

Warm times are the median / min over ``reps`` calls (each ended with block_until_ready);
compile time is first-call minus warm. Load average is printed so noisy runs can be spotted.
"""

import argparse
import os
import statistics
import time
from functools import partial

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from biosym.constraints import dynamics  # noqa: E402
from biosym.model.model import BiosymModel  # noqa: E402


def timed(fn, args, reps):
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    return first, statistics.median(ts), min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--label", default="")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--muscles", action="store_true", help="fit muscle paths (slow)")
    args = ap.parse_args()

    print(f"load average at start: {os.getloadavg()}")
    model = BiosymModel(args.model, compile_eom=False, fit_muscle_paths=args.muscles)
    consts = model.default_constants
    rng = np.random.default_rng(0)
    s = model.default_states
    q = np.asarray(s.q) + rng.uniform(-0.2, 0.2, s.q.shape)
    for i, n in enumerate(model.coordinates.names):
        if n.endswith(("_ty",)):
            q[i] = 1.0
    s = s.replace(q=jnp.asarray(q), qd=jnp.asarray(rng.uniform(-0.5, 0.5, s.qd.shape)),
                  qdd=jnp.asarray(rng.uniform(-1, 1, s.qd.shape)))
    s_prev = s.replace(qd=s.qd + 0.01)
    h = jnp.asarray(0.02)

    rows = {}
    rnea = model.run["rnea"]
    rnea_c = model.run["rnea_contact"]
    rows["rnea fwd (plain)"] = timed(jax.jit(rnea), (s, consts), args.reps)
    rows["rnea_contact fwd"] = timed(jax.jit(rnea_c), (s, consts), args.reps)
    jac_c = jax.jit(jax.jacobian(rnea_c, argnums=0))
    rows["rnea_contact jacobian (autodiff, wrt all states)"] = timed(jac_c, (s, consts), args.reps)
    f_bwd = partial(dynamics.conf_bwd, model)
    rows["dynamics node residual (conf_bwd)"] = timed(jax.jit(f_bwd), (s, s_prev, h, consts), args.reps)
    j_bwd = jax.jit(jax.jacobian(f_bwd, argnums=(0, 1, 2)))
    rows["dynamics node Jacobian (as in dynamics.get_jacobian)"] = timed(j_bwd, (s, s_prev, h, consts), args.reps)

    # Production shape: the Jacobian of all nodes at once, as dynamics.jacobian vmaps it.
    nn = 50
    stack = lambda x: jnp.broadcast_to(x, (nn,) + jnp.shape(x)) if x is not None else None
    s_n = jax.tree_util.tree_map(stack, s)
    sp_n = jax.tree_util.tree_map(stack, s_prev)
    h_n = jnp.full((nn,), 0.02)
    vres = jax.jit(jax.vmap(f_bwd, in_axes=(0, 0, 0, None)))
    vjac = jax.jit(jax.vmap(jax.jacobian(f_bwd, argnums=(0, 1, 2)), in_axes=(0, 0, 0, None)))
    rows["x50 nodes: dynamics residual"] = timed(vres, (s_n, sp_n, h_n, consts), args.reps)
    rows["x50 nodes: dynamics Jacobian"] = timed(vjac, (s_n, sp_n, h_n, consts), args.reps)

    print(f"\n== {args.label or args.model}  (nq={model.coordinates.n}, nvpn={s.size()}) ==")
    print(f"{'':58s} {'compile+1st':>12s} {'warm med':>10s} {'warm min':>10s}")
    for k, (first, med, mn) in rows.items():
        print(f"{k:58s} {first:11.2f}s {med*1e3:8.2f}ms {mn*1e3:8.2f}ms")
    print(f"load average at end: {os.getloadavg()}")


if __name__ == "__main__":
    main()
