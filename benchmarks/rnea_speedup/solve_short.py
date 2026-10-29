"""A short IPOPT run (max_iter from the config) for comparing iterates with and without the fast muscle Jacobian.

    env -u PYTHONPATH BIOSYM_FAST_MUSCLE_JACOBIAN=0 python benchmarks/rnea_speedup/solve_short.py CONFIG > off.log
    env -u PYTHONPATH BIOSYM_FAST_MUSCLE_JACOBIAN=1 python benchmarks/rnea_speedup/solve_short.py CONFIG > on.log
"""
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

from biosym.ocp import collocation

ocp = collocation.Collocation(sys.argv[1])
t0 = time.perf_counter()
ocp.solve()
print(f"SOLVE WALL TIME: {time.perf_counter() - t0:.1f} s")
