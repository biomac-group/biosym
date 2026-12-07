# Timing of the 3D 3.5 m/s solves with the regenerated sipp_generic_runmad model (run r3, 2026-11-06)

Hardware: asm-biomac-ws01, AMD Ryzen 9 9950X, JAX on CPU, Linux. IPOPT (conda cyipopt 1.6.0, env dorschky-cyipopt,
Python 3.13), linear solver ma57 (HSL), one process, OMP_NUM_THREADS=1, fresh HOME (cold model and JAX caches, also the
muscle-path fit of the new osim). Idle machine apart from another user's MATLAB. Model: sipp_runmad (regenerated,
calcn mass doubled, talus dummy, arm actuators and 12 contact spheres), 50 nodes. Driver: run_timing.py (mirrors
examples/simulations_3d/01..03: prior guess seed 1, standing from it, running 3.5 m/s from the standing solution).
Log: run_r3.log, numbers: timing_r3.json. Arm effort penalises the raw control (no gear scaling).

| Step | Build (s) | Solve (s) | IPOPT iterations | Status | Objective |
|---|---|---|---|---|---|
| Standing from the prior guess (guess itself 5.4 s extra) | 27 (12 s of it Collocation setup) | 1.9 | 125 | 0 Optimal | 1.7e-4 |
| Running 3.5 m/s from the standing solution | 37 (36 s setup) | 611 | 2319 | 0 Optimal | -3.5859 |

Total in one process, including imports, builds, prior guess and both solves: 686 s = 11.4 min.
Running solve: IPOPT linear algebra 439 s, function evaluations 172 s.

Previous runs: previous model (timing_before_new_model.md, run r2): 1072 s (17.9 min), 6544 iterations, objective
-3.5977. Before the arm fix (timing_before_arm_fix.md, run r1): 474 s and 3163 iterations, -3.119.
Previous results are kept as *_before_new_model.pkl and *_before_arm_fix.pkl in this folder.
