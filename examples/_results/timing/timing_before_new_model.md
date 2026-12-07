# Timing of the 3D 3.5 m/s solves after the arm effort fix (run r2, 2026-11-06)

Hardware: asm-biomac-ws01, AMD Ryzen 9 9950X, JAX on CPU, Linux. IPOPT (conda cyipopt 1.6.0, env dorschky-cyipopt,
Python 3.13), linear solver ma57 (HSL), one process, OMP_NUM_THREADS=1, fresh HOME (cold model and JAX caches).
Model: sipp_runmad, 50 nodes. Driver: run_timing.py (mirrors examples/simulations_3d/01..03: prior guess seed 1,
standing from it, running 3.5 m/s from the standing solution via running3d.yaml). Log: run_r2.log, numbers: timing_r2.json.
Code state: snapshot of the working tree (arm effort now penalises the raw control, no gear scaling).

| Step | Setup/build (s) | Solve (s) | IPOPT iterations | Status | Objective |
|---|---|---|---|---|---|
| Standing from the prior guess (seed guess 5.6 s extra) | 27 build + 12 setup | 1.8 | 101 | 0 Optimal | 3.8e-5 |
| Running 3.5 m/s from the standing solution | 37 build (36 setup) | 996 | 6544 | 0 Optimal | -3.5977 |

Total in one process, including imports and builds: 1072 s (17.9 min). IPOPT time without function evaluations 513 s,
function evaluations 483 s in the running solve.

Before the fix (timing_before_arm_fix.md, run r1, first solve): running took 474 s and 3163 iterations, objective
-3.1194. The stored solution replaced by this run (running_3d_solution_before_arm_fix.pkl) had objective -3.5909,
solved in 1345 s. Objectives of different fixes are only roughly comparable (the effort term changed its scaling).
Files: standing_3d_solution_before_arm_fix.pkl, running_3d_solution_before_arm_fix.pkl and the matching summaries are
the previous results; the r1 files are older still.
