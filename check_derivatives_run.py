import os
import sys
import yaml
import numpy as np

# Set paths
repo_root = os.path.abspath(os.path.dirname(__file__))
demo_dir = os.path.join(repo_root, "dorschky_demo")
src_dir = os.path.join(demo_dir, "src")
for p in (src_dir, demo_dir, repo_root):
    if p not in sys.path:
        sys.path.insert(0, p)

from biosym.ocp import collocation
from biosym.model.model import load_model

standing_yaml = os.path.join(demo_dir, "configs", "standing2d.yaml")
with open(standing_yaml, "r") as f:
    config = yaml.safe_load(f)["collocation"]

config["settings"]["model"] = os.path.abspath(
    os.path.join(repo_root, config["settings"]["model"])
)

model = load_model(config["settings"]["model"], force_rebuild=True)
ocp = collocation.Collocation(model, config)

# Initial guess setup like create_initial_guess.py
total_mass = sum(
    float(body["mass"][0]) if isinstance(body["mass"], (list, np.ndarray)) else float(body["mass"])
    for body in ocp.model.dicts["bodies"]
)
import jax.numpy as jnp
ig_states = ocp.initial_guess_states
q_ig = jnp.asarray(ig_states.q).at[0, 1].set(0.054)
ig_states = ig_states.replace(q=q_ig)

if hasattr(ocp.model, "contact_model") and ocp.model.contact_model is not None:
    gc_seed = np.zeros((1, ocp.model.contact_model.get_n_states()))
    gc_seed[0, 0] = -0.06
    gc_seed[0, 1] = 0.0
    gc_seed[0, 4] = 0.1636
    gc_seed[0, 5] = 0.0
    gc_seed[0, 8] = -0.06
    gc_seed[0, 9] = 0.0
    gc_seed[0, 12] = 0.1636
    gc_seed[0, 13] = 0.0
    ig_states = ig_states.replace(gc_model=jnp.asarray(gc_seed))

forces_act = ocp.model.run["actuator_model"](ig_states, ocp.model.default_constants).flatten()
tau_ig = jnp.asarray(ig_states.tau).at[0].set(forces_act)
ig_states = ig_states.replace(tau=tau_ig)
ocp.initial_guess_states = ig_states
ocp.x0 = collocation.utils.states_dict_to_x(ocp.initial_guess_states, None)

print("Running check_derivatives...")
res = ocp.problem.check_derivatives()
import pprint
pprint.pprint({k: v for k, v in res.items() if k not in ["gradient_error", "jacobian_error"]})
if not res["jacobian_ok"]:
    print("\n--- Jacobian Error Max Diff ---")
    pprint.pprint(res["jacobian_error"]["max_diff"])
    pprint.pprint(res["jacobian_error"]["max_diff_var"])
    pprint.pprint(res["jacobian_error"]["max_diff_con"])
    print("\nMismatches summary (first 10):")
    pprint.pprint(res["jacobian_error"]["mismatches"][:10])
if not res["gradient_ok"]:
    print("\n--- Gradient Error Max Diff ---")
    pprint.pprint(res["gradient_error"]["max_diff"])
    pprint.pprint(res["gradient_error"]["mismatches"][:10])
