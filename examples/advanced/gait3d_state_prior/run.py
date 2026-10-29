"""
Solve the muscle-driven 3D walking problem with the learned state prior.

    uv run python examples/advanced/gait3d_state_prior/run.py [config.yaml] [--no-dashboard]

Progress: IPOPT's iteration table goes to stdout (redirect it to a file and tail
it), and a live dashboard of the individual objective terms is served at
http://127.0.0.1:8050 for as long as the process runs.
"""
import sys

import jax

jax.config.update("jax_enable_x64", True)

from biosym.ocp import collocation  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
config = args[0] if args else "examples/advanced/gait3d_state_prior/walking3d_state_prior.yaml"

ocp = collocation.Collocation(config)
if "--no-dashboard" not in sys.argv:
    ocp.enable_logging(log_interval=5, launch_dashboard=True, open_browser=False)
x, info = ocp.solve()
print("IPOPT status:", info.get("status"), info.get("status_msg"))
