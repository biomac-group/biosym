"""Timing driver for the 3D solves (mirrors examples/simulations_3d/01..03 with timers). Usage: run_timing.py TAG

01: prior-based guess (seed 1); 02: standing from that guess; 03: running at 3.5 m/s from the standing solution.
Results land in examples/_results (solutions as written by the yaml output files, summaries) and timing_<TAG>.json.
"""
import json, os, shutil, sys, time
t_start = time.perf_counter()
import yaml
from biosym.ocp.collocation import Collocation
from biosym.ocp.utils.prior_guess import make_prior_guess
from biosym.ocp.utils.vectorize import states_dict_to_x
from biosym.results.summary import save_summary, summarize_solution
from biosym.utils.paths import find_repo_root

tag = sys.argv[1]
LS = os.environ.get("BIOSYM_LS", "ma57")
def with_ls(path):
    c = yaml.safe_load(open(path)); c["collocation"]["settings"]["linear_solver"] = LS
    yaml.safe_dump(c, open(path, "w"), sort_keys=False); return path
ROOT = find_repo_root(); os.chdir(ROOT)
R = os.path.join(ROOT, "examples", "_results")
out = {"tag": tag, "linear_solver": LS, "t_import": time.perf_counter() - t_start}

def timed(key, fn):
    t = time.perf_counter(); r = fn(); out[key] = time.perf_counter() - t; print(key, out[key], flush=True); return r

def info_of(prefix, sol):
    i = sol.info
    out[prefix] = {"status": int(i["status"]), "msg": str(i.get("status_msg")), "obj": float(i["obj_val"]),
                   "iters": int(i.get("iter_count", -1)), "wall_time_setup": float(i["wall_time_setup"]),
                   "wall_time_solve": float(i["wall_time_solve"])}
    print(prefix, out[prefix], flush=True)

def dump():
    out["t_total"] = time.perf_counter() - t_start
    json.dump(out, open(os.path.join(R, "timing", f"timing_{tag}.json"), "w"), indent=1)

tmp_st = shutil.copy(os.path.join(ROOT, "examples", "standing3d.yaml"), os.path.join(ROOT, "examples", "_standing_tmp.yaml"))
standing = timed("t_build_standing", lambda: Collocation(with_ls(tmp_st)))
guess = timed("t_prior_guess", lambda: make_prior_guess(standing.model, standing.settings, standing.initial_guess_states, seed=1))
standing.x0 = states_dict_to_x(guess["states"], None)
sol = timed("t_solve_standing", standing.solve)
info_of("standing", sol)
save_summary(summarize_solution(standing, sol), os.path.join(R, "standing_3d_summary.pkl"))
dump()
if out["standing"]["status"] != 0:
    sys.exit("standing did not converge")
cfg = with_ls(os.path.join(ROOT, "examples", "running3d.yaml"))
running = timed("t_build_running", lambda: Collocation(cfg))
sol = timed("t_solve_running", running.solve)
info_of("running", sol)
save_summary(summarize_solution(running, sol), os.path.join(R, "running_3d_summary.pkl"))
dump()
os.remove(tmp_st)
