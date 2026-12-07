# Timing of the 3D 3.5 m/s solves (clean run, 2026-11-06)

Hardware: asm-biomac-ws01, AMD Ryzen 9 9950X (16 cores / 32 threads), RTX 4090 (not used, JAX ran on CPU, jax 0.10.2),
Linux. IPOPT 3.14.19 (conda cyipopt 1.6.0), linear solver ma57 (HSL, /usr/local/lib/libhsl.so), one OS process,
OMP_NUM_THREADS=1. Model: sipp_runmad, 50 nodes, Euler. Driver: run_timing.py (same steps as
examples/04_predictive_simulation_3d.py with BIOSYM_EXAMPLE_FULL=1, plus timers). Logs: first_r1.log, next_r1.log.
Background load: another user's MATLAB (about 0.4 core) ran throughout; nothing else heavy.

| Step | Setup/build (s) | Solve (s) | IPOPT iterations | Status | Objective |
|---|---|---|---|---|---|
| FIRST: standing from prior guess (cold caches) | 57 (model + JIT; 12 s of it in Collocation setup) | 1.8 | 79 | 0 Optimal | 3.8e-5 |
| FIRST: running 3.5 m/s from the standing solution | 38 | 474 | 3163 | 0 Optimal | -3.1194 |
| NEXT: running 3.5 m/s warm-started from the first running solution (new process, warm caches) | 18 | 841 | 1818 | 0 Optimal | -3.1413 |

First solve in total (seed guess 5 s + standing + running, incl. builds): about 575 s (9.6 min).
Next solve in total: about 862 s (14.4 min).

Notes: "cold caches" means a fresh HOME, i.e. empty ~/.biosym model and JAX compilation caches. The next solve ran in a
new process with the caches written by the first. The warm start only passes x0; IPOPT still starts with its default
barrier parameter, so it leaves the start point and ends at a slightly better local optimum (-3.141 vs -3.119). It
needed fewer iterations but each was slower (0.46 s vs 0.15 s), so it was not faster in wall time. Time inside IPOPT (factorizations, w/o function evaluations): 233 s first vs 706 s next; function evaluations 241 s vs 135 s. The extra cost is linear algebra (more regularization/refactorizations near the previous optimum), not machine contention.
Files: standing_3d_summary_r1.pkl, running_3d_summary_r1.pkl (copied to examples/_results/), running_3d_next_r1.pkl,
running_3d_solution_r1.pkl, standing_3d_solution_r1.pkl, timing_*.json.
