"""
Benchmark: ABA (proper) vs. mass-matrix + linalg.solve (current dynamics_aba.py approach).

Measures both:
  • Compile time  – first JIT call including XLA compilation
  • Runtime       – subsequent calls (post-compilation, steady state)

Two things are compared:
  1. Forward dynamics (qdd):
       A) model mass_matrix + model forcing  → linalg.solve(M, F)
       B) get_aba_biosym (real O(n) ABA)
  2. Full Jacobian of qdd w.r.t. the state vector (needed for the OCP):
       A) jax.jacobian over the M\\F path
       B) jax.jacobian over the ABA path (auto-diff)

Run:
    uv run python benchmarks/bench_aba_vs_mass_matrix.py
"""

import time

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from biosym.model import model as model_module
from biosym.utils.aba import get_aba_biosym

MODEL_YAML = "tests/models/gait2d_torque/gait2d_torque.yaml"
N_WARMUP   = 5    # additional warm-up calls after first compile call
N_TRIALS   = 50   # steady-state timing trials


def timeit_with_compile(fn, *args, n_warmup=N_WARMUP, n_trials=N_TRIALS, label=""):
    """
    Returns (compile_ms, steady_ms).

    compile_ms  – wall time of the very first call (includes XLA compilation)
    steady_ms   – mean wall time of subsequent calls after n_warmup more warm-ups
    """
    # --- compile ---
    t0 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    compile_ms = 1000 * (time.perf_counter() - t0)

    # --- additional warm-up (e.g. for internal caches) ---
    for _ in range(n_warmup):
        out = fn(*args)
        jax.block_until_ready(out)

    # --- steady-state ---
    t0 = time.perf_counter()
    for _ in range(n_trials):
        out = fn(*args)
        jax.block_until_ready(out)
    steady_ms = 1000 * (time.perf_counter() - t0) / n_trials

    print(f"  {label:<55s}  compile={compile_ms:8.1f} ms   steady={steady_ms:7.4f} ms/call")
    return out, compile_ms, steady_ms


def main():
    print("Loading model …")
    m  = model_module.load_model(MODEL_YAML)
    sd = m.default_inputs

    states = sd.states
    consts = sd.constants

    # ── build callables ──────────────────────────────────────────────────────
    mass_fn    = jax.jit(m.run["mass_matrix"])
    forcing_fn = jax.jit(m.run["forcing"])

    @jax.jit
    def current_qdd(states, constants):
        M = mass_fn(states, constants)
        F = forcing_fn(states, constants)
        return jnp.linalg.solve(M, F).squeeze(-1)

    aba_fn  = get_aba_biosym(m)
    aba_jit = jax.jit(aba_fn)

    model_vec = states.model

    @jax.jit
    def current_qdd_model(model_vec, constants):
        s = states.replace(model=model_vec)
        return current_qdd(s, constants)

    @jax.jit
    def aba_model(model_vec, constants):
        s = states.replace(model=model_vec)
        return aba_jit(s, constants)

    jac_current_fn    = jax.jit(jax.jacobian(current_qdd_model))
    jac_aba_auto_fn   = jax.jit(jax.jacobian(aba_model))

    # ── correctness ──────────────────────────────────────────────────────────
    print("\nCorrectness check (should be near-zero):")
    qdd_cur = jax.block_until_ready(current_qdd(states, consts))
    qdd_aba = jax.block_until_ready(aba_jit(states, consts))
    diff = jnp.max(jnp.abs(qdd_cur - qdd_aba))
    print(f"  max |qdd_current - qdd_aba| = {float(diff):.3e}")

    # ── forward dynamics ─────────────────────────────────────────────────────
    print("\n=== Forward dynamics (qdd) ===")
    print(f"  {'label':<55s}  {'compile':>12s}   {'steady':>14s}")
    print(f"  {'-'*55}  {'-'*12}   {'-'*14}")
    _, tc_cur, ts_cur = timeit_with_compile(
        current_qdd, states, consts, label="M\\F  (mass_matrix + linalg.solve)")
    _, tc_aba, ts_aba = timeit_with_compile(
        aba_jit, states, consts, label="ABA  (get_aba_biosym)")

    print(f"\n  Compile ratio  ABA / M\\F : {tc_aba/tc_cur:.2f}×")
    print(f"  Runtime ratio  ABA / M\\F : {ts_aba/ts_cur:.2f}×  "
          f"({'faster' if ts_aba < ts_cur else 'slower'})")

    # breakdown
    print("\n  (breakdown of M\\F compile + runtime)")
    timeit_with_compile(mass_fn,    states, consts, label="    mass_matrix alone")
    timeit_with_compile(forcing_fn, states, consts, label="    forcing alone")

    # ── Jacobians ────────────────────────────────────────────────────────────
    print("\n=== Jacobian of qdd w.r.t. states.model ===")
    print(f"  {'label':<55s}  {'compile':>12s}   {'steady':>14s}")
    print(f"  {'-'*55}  {'-'*12}   {'-'*14}")
    _, tc_jc, ts_jc = timeit_with_compile(
        jac_current_fn, model_vec, consts, label="jax.jacobian( M\\F path )")
    _, tc_ja, ts_ja = timeit_with_compile(
        jac_aba_auto_fn, model_vec, consts, label="jax.jacobian( ABA path )")

    print(f"\n  Compile speedup  ABA-auto   vs M\\F : {tc_jc/tc_ja:.2f}×")
    print(f"  Runtime speedup  ABA-auto   vs M\\F : {ts_jc/ts_ja:.2f}×  "
          f"({'faster' if ts_ja < ts_jc else 'slower'})")

    # ── summary table ────────────────────────────────────────────────────────
    print("\n\n" + "="*75)
    print("SUMMARY")
    print("="*75)
    print(f"{'Method':<40s} {'Compile (ms)':>14s} {'Steady (ms/call)':>18s}")
    print("-"*75)
    rows = [
        ("Forward: M\\F",             tc_cur, ts_cur),
        ("Forward: ABA",              tc_aba, ts_aba),
        ("Jacobian: M\\F",            tc_jc,  ts_jc),
        ("Jacobian: ABA auto-diff",   tc_ja,  ts_ja),
    ]
    for name, tc, ts in rows:
        print(f"  {name:<38s} {tc:>14.1f} {ts:>18.4f}")
    print("="*75)

    winner_compile = "M\\F" if tc_jc < tc_ja else "ABA-auto"
    winner_runtime = "M\\F" if ts_jc < ts_ja else "ABA-auto"
    print(f"\n  Jacobian: better compile  → {winner_compile}")
    print(f"  Jacobian: better runtime  → {winner_runtime}")
    verdict = (
        "✅ Keep M\\F (current approach) — faster on both compile and runtime."
        if winner_compile == "M\\F" and winner_runtime == "M\\F"
        else "⚠ Switch to ABA may be worth exploring — check numbers above."
    )
    print(f"\n  {verdict}")


if __name__ == "__main__":
    main()
