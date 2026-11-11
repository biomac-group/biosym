"""
A Sprint Start with Hand Contact
================================

I wanted to do something funky, so here's a scratch example of a sprint start with hand contact. 
I use the 3D model of the running example, add a contact sphere to each wrist, and try to predict a sprint start in three steps. 
I didn't use any data for this, so the result is not realistic, it should rather give inspiration for what you can do with biosym. 

First, I let claude imagine a set position, where the hands are on the ground, the front leg is angled under the body, the rear
leg is stretched behind and the hips are about as high as the shoulders. Standing models cannot start like this because
they only touch the ground with their feet. This example adds a Hunt-Crossley contact sphere to each wrist of the 3D
muscle model and predicts the start in three steps:

1. **Set position.** A static problem finds the equilibrium of an imagined sprint start posture. The kinematics are free
   inside narrow ranges and the only cost is a very small effort. The load on both wrists is checked.
2. **Fast running.** Half a stride of running at 5.6 m/s, the goal of the start.
3. **Start.** A dynamic problem of 100 nodes begins exactly in the set position (every state of node 0 is pinned to the
   static solution). The duration is free and is the objective: reach *any* state of the running stride as fast as
   possible, with a small effort.

The video shows the stored start in slow motion, three times slower than real time. It holds the set position for a
moment, then plays the start and one stride of the running solution that the start runs into.

.. raw:: html

   <video class="bs-video" style="aspect-ratio: 16 / 9; max-width: 960px" poster="../../_static/videos/sprint_start_3d.png" autoplay loop muted playsinline controls>
     <source src="../../_static/videos/sprint_start_3d.webm" type="video/webm">
     <source src="../../_static/videos/sprint_start_3d.mp4" type="video/mp4">
     <a href="../../_static/videos/sprint_start_3d.mp4">Download the video (mp4)</a>
   </video>

Everything the example needs is in this file: the model files and the setup files (``.yaml``) are written by the code
below, and the two objectives that are not part of biosym are defined here.

The solves only run if you set ``BIOSYM_EXAMPLE_FULL=1`` (the three solves take about two hours together). Otherwise the
stored results of an earlier run are plotted. ``BIOSYM_EXAMPLE_VIEW=1`` opens the 3D viewer at the end.
"""
# sphinx_gallery_thumbnail_path = '_static/videos/sprint_start_3d.png'
import os

import cloudpickle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.optimize import least_squares

from biosym.constraints.periodicity import get_symmetry_indices, get_symmetry_signs
from biosym.model.model import load_model
from biosym.objectives.base_objective import BaseObjective
from biosym.ocp.collocation import Collocation
from biosym.ocp.utils.initial_guess import _with_contact_states
from biosym.ocp.utils.prior_guess import coordinate_names, equilibrate_muscles
from biosym.ocp.utils.vectorize import states_dict_to_x
from biosym.results.summary import load_summary, plot_summary, save_summary, summarize_solution
from biosym.utils import states as biosym_states
from biosym.utils.paths import find_repo_root

ROOT = find_repo_root()
RESULTS = os.environ.get("BIOSYM_EXAMPLE_RESULTS_DIR", os.path.join(ROOT, "examples", "_results"))
FILES = os.path.join(RESULTS, "sprint_start_files")  # the model files and setup files written below
FULL = os.environ.get("BIOSYM_EXAMPLE_FULL") == "1"
MAX_ITER = int(os.environ.get("BIOSYM_EXAMPLE_MAX_ITER", 10000))
SPEED = 5.6  # speed of the running stride that ends the start, m/s
os.makedirs(FILES, exist_ok=True)

# %%
# A sphere at each wrist
# ----------------------
# The contact file of the shipped ``sipp_runmad`` model lists twelve spheres under the feet. The code below copies it and
# adds one sphere at the origin of each hand body, which is the wrist joint. The wrist spheres use the contact
# parameters of the feet (Hunt-Crossley law, implicit contact forces). The model setup file is the shipped one with the
# new contact file.

MODEL_DIR = os.path.join(ROOT, "docs", "_models", "sipp_runmad")
WRIST_SPHERES = """  <geometry type="ContactSphere" name="sphere_Rwrist" body="hand_r" pos="0 0 0" radius="0.04"/>
  <geometry type="ContactSphere" name="sphere_Lwrist" body="hand_l" pos="0 0 0" radius="0.04"/>
"""


def write_model_files():
    """Write the contact file with the wrist spheres and the model setup file that uses it; return the setup file."""
    with open(os.path.join(MODEL_DIR, "contact_implicit.xml")) as file:
        contact = file.read()
    contact_file = os.path.join(FILES, "contact_sprint.xml")
    with open(contact_file, "w") as file:
        file.write(contact.replace("</ground_contact_model>", WRIST_SPHERES + "</ground_contact_model>"))
    with open(os.path.join(MODEL_DIR, "sipp_runmad.yaml")) as file:
        model = yaml.safe_load(file)
    model["model"]["name"] = os.path.join(MODEL_DIR, "sipp_runmad.osim")
    model["model"]["additional_parameters"]["ground_contact"]["file"] = contact_file
    model_file = os.path.join(FILES, "sipp_runmad_wrist.yaml")
    with open(model_file, "w") as file:
        yaml.safe_dump(model, file, sort_keys=False)
    return model_file


MODEL_FILE = write_model_files()

# %%
# An imagined set position
# ------------------------
# The angles below describe the posture in degrees: the front (left) leg is angled under the body with a bent knee,
# the rear (right) leg is stretched behind with the heel up, both feet are on the forefoot, the trunk leans over the
# hands and the arms are straight. They are rough. Hands and toes must touch the ground, and a millimetre of
# penetration is a large force, so a small least-squares fit moves the legs and the pelvis until the wrist spheres and the
# toe spheres of both feet sit 1.5 mm in the ground.

IMAGINED = dict(  # degrees, pelvis_ty in m
    pelvis_tilt=-68, pelvis_ty=0.53, lumbar_extension=-35,
    hip_flexion_l=74, knee_angle_l=-104, ankle_angle_l=35, mtp_angle_l=11,   # front leg, angled under the body
    hip_flexion_r=28, knee_angle_r=-43, ankle_angle_r=35, mtp_angle_r=-39,   # rear leg, stretched behind
    arm_flex_r=86, arm_flex_l=86, elbow_flex_r=14, elbow_flex_l=14, pro_sup_r=90, pro_sup_l=90,
)
PENETRATION = 0.0015  # m


def place_on_ground(model, imagined):
    """Fit the imagined posture so that the wrist and toe spheres touch the ground (soft pull to the imagined angles)."""
    gc, constants = model.gc_model, model.default_constants.filter("model").to_array()
    names = coordinate_names(model)
    sphere = {g.name: (i, g.radius) for i, g in enumerate(gc.geometries) if hasattr(g, "radius")}
    height = lambda q: np.asarray(gc._geometry_kinematics(jnp.asarray(q), jnp.zeros(len(q)), constants)[0])[:, 1]
    q_imagined = np.zeros(len(names))
    for key, value in imagined.items():
        q_imagined[names.index(key)] = value if key == "pelvis_ty" else np.deg2rad(value)
    free = [names.index(n) for n in imagined if n.startswith(("hip_", "knee_", "ankle_", "mtp_", "pelvis_t"))
            or n in ("lumbar_extension", "arm_flex_r", "arm_flex_l", "elbow_flex_r", "elbow_flex_l")]
    touching = [sphere[n] for n in ("sphere_Rwrist", "sphere_Lwrist", "sphere_Rs5", "sphere_Rs6", "sphere_Ls5", "sphere_Ls6")]
    heel_up = sphere["sphere_Ls1"][0], sphere["sphere_Rs1"][0]

    def residual(v):
        q = q_imagined.copy()
        q[free] = v
        y = height(q)
        contact = [(y[i] - (r - PENETRATION)) * 80 for i, r in touching]
        heels = [max(0.0, 0.10 - y[i]) * 10 for i in heel_up]  # the heels stay off the ground
        return np.array(contact + heels + list((v - q_imagined[free]) * 3.0))

    fit = least_squares(residual, q_imagined[free], diff_step=1e-3, xtol=1e-12, ftol=1e-12)
    q = q_imagined.copy()
    q[free] = fit.x
    return q


def make_pose_guess(model, settings, guess_template, q):
    """One-node initial guess at a pose: muscles at force equilibrium and the contact states of the contact law."""
    bounds = settings["bounds"]
    q = np.clip(np.asarray(q, dtype=float), np.asarray(bounds["min"].q)[0], np.asarray(bounds["max"].q)[0])
    block = equilibrate_muscles(model, q)[0]
    block = np.clip(block, np.asarray(bounds["min"].actuator_model)[0], np.asarray(bounds["max"].actuator_model)[0])
    guess = guess_template.replace(q=jnp.asarray(q)[None], qd=jnp.zeros_like(guess_template.qd),
                                   actuator_model=jnp.asarray(block)[None], gc_model=jnp.zeros_like(guess_template.gc_model))
    return _with_contact_states(guess, model)


# %%
# The setup files
# ---------------
# The three problems are written as dictionaries and saved as ``.yaml`` files in ``examples/_results/sprint_start_files``.
# Paths of the model and of the results are absolute, so the files work from any folder.

IPOPT = dict(tol=1e-3, acceptable_tol=1e-3, acceptable_dual_inf_tol=1e-3, dual_inf_tol=1e-3, constr_viol_tol=1e-4,
             max_iter=MAX_ITER)
STATIC_SOLUTION = os.path.join(RESULTS, "sprint_static_solution.pkl")
RUNNING_SOLUTION = os.path.join(RESULTS, "sprint_running_solution.pkl")
START_SOLUTION = os.path.join(RESULTS, "sprint_start_solution.pkl")


def effort(select, weight):
    """An effort term on the muscles or on the arm torques."""
    return {"name": "effort_term", "weight": weight, "args": {"select": select}}


STATIC = {"collocation": {
    "name": "sprint_static",
    "description": "The set position of a sprint start: one node, static equilibrium, kinematics free inside ranges "
                   "around the imagined posture, a very small effort.",
    "settings": {"model": MODEL_FILE, "nnodes": 1, "output": {"file": STATIC_SOLUTION},
                 **{**IPOPT, "tol": 1e-4, "acceptable_tol": 1e-4, "dual_inf_tol": 1e-4, "constr_viol_tol": 1e-3,
                    "max_iter": min(3000, MAX_ITER)}},
    "objectives": [effort("muscles", 0.01), effort("torques", 0.01)],
    "constraints": [{"name": "dynamics"}],
    "bounds": {
        "fix": {"pelvis_rotation": 0.0, "pelvis_tx": 0.0, "pelvis_tz": 0.0},   # the set position has no place or heading
        "coordinate_ranges_unit": "deg",
        "coordinate_ranges": {   # around the imagined posture
            "pelvis_obliquity": [-2, 2], "pelvis_tilt": [-78, -58], "pelvis_ty": [0.38, 0.62],   # ty in metres
            "lumbar_extension": [-38, -25], "lumbar_bending": [-2, 2], "lumbar_rotation": [-2, 2],
            "hip_flexion_l": [62, 78], "hip_adduction_l": [-3, 8], "hip_rotation_l": [-3, 3], "knee_angle_l": [-115, -92],
            "ankle_angle_l": [22, 38], "subtalar_angle_l": [-3, 3], "mtp_angle_l": [-10, 30],
            "hip_flexion_r": [18, 40], "hip_adduction_r": [-3, 8], "hip_rotation_r": [-3, 3], "knee_angle_r": [-55, -32],
            "ankle_angle_r": [22, 38], "subtalar_angle_r": [-3, 3], "mtp_angle_r": [-50, -25],
            "arm_flex_*": [76, 88], "arm_add_*": [-5, 5], "arm_rot_*": [-10, 10], "elbow_flex_*": [2, 30],
            "pro_sup_*": [75, 105]}}}}

START = {"collocation": {
    "name": "sprint_start",
    "description": "From the set position (node 0 pinned) to any state of a running stride as fast as possible: the duration "
                   "is free and is the objective, plus a small effort. The objective that pulls the end onto the stride "
                   "and the pinning of node 0 are added in Python.",
    "settings": {"model": MODEL_FILE, "nnodes": 100,
                 "discretization": {"type": "euler", "args": {"weight": 10, "coordinate": "pelvis_tx"}},
                 "output": {"file": START_SOLUTION}, **IPOPT},
    "objectives": [effort("muscles", 0.03), effort("torques", 0.03)],
    "constraints": [{"name": "dynamics"}],
    "initial_guess": {"type": "from_file", "file": STATIC_SOLUTION},   # replaced by the transition guess below
    "bounds": {"dur": [0.1, 1.5], "speed": [0, 15], "from_model": True}}}


def write_yaml(config, name):
    """Write a setup dictionary to a file in ``FILES`` and return its path."""
    path = os.path.join(FILES, name)
    with open(path, "w") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    return path


def running_config():
    """
    The running problem: the shipped half-stride running setup of the 3D running example at ``SPEED``.

    It starts from the 3.5 m/s result of that example if it is stored, otherwise from the standing result.
    """
    with open(os.path.join(ROOT, "examples", "running3d.yaml")) as file:
        config = yaml.safe_load(file)
    run = config["collocation"]
    run["bounds"]["speed"] = SPEED
    run["settings"]["output"]["file"] = RUNNING_SOLUTION
    run["settings"]["max_iter"] = MAX_ITER
    run["bounds"]["dur"] = [0.15, 0.4]   # a faster stride has a shorter half cycle
    slow = os.path.join(RESULTS, "running_3d_solution.pkl")
    if os.path.exists(slow):
        run["initial_guess"]["file"] = slow
    return write_yaml(config, "running.yaml")


# %%
# Two objectives that are not part of biosym
# ------------------------------------------
# ``DurationObjective`` is the global duration of the movement. ``NearestStateObjective`` pulls the last node onto the
# running stride: the stored half stride and its left/right mirror image give a full stride, and the cost is the smooth
# minimum over all stride nodes of the squared distance in the coordinates and the joint speeds (without the forward
# position). So the movement may end in *any* phase of the stride, and the duration objective picks the fastest one.


def load_pickle(path):
    """Load a stored solution: ``((states, globals), info, settings)``."""
    with open(os.path.expanduser(path), "rb") as file:
        return cloudpickle.load(file)


class DurationObjective(BaseObjective):
    """The duration of the movement in seconds (the global ``dur``): reach the end state as fast as possible."""

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings

    def _get_info(self):
        return {"name": "duration", "description": "Duration of the movement.", "required_variables": {"globals": ["dur"]}}

    def get_objfun(self):
        return jax.jit(lambda states, globals_: globals_.dur)

    def get_gradient(self):
        return jax.jit(jax.grad(lambda states, globals_: globals_.dur, argnums=[0, 1]))


class NearestStateObjective(BaseObjective):
    """
    Distance of the last node to the nearest state of a running stride: the end may be any phase of the stride.

    The cost is the smooth minimum (over the stride nodes) of ``sum (q_end - q_k)^2 + qd_scale * sum (qd_end - qd_k)^2``
    without the forward position.

    Parameters
    ----------
    model : BiosymModel
        The model of the problem.
    settings : dict
        Collocation settings (uses ``nnodes``).
    file : str
        Pickle of the running solution (half stride).
    sharpness : float, optional
        Sharpness of the smooth minimum. Default 100.
    qd_scale : float, optional
        Weight of the speed differences against the coordinate differences. Default 0.01.
    negate : sequence of str, optional
        Coordinates that change sign under the left/right mirror.
    """

    def __init__(self, model, settings, **kwargs):
        self.model, self.settings = model, settings
        self.beta = float(kwargs.get("sharpness", 100.0))
        self.qd_scale = float(kwargs.get("qd_scale", 0.01))
        negate = kwargs.get("negate", ("pelvis_rotation", "pelvis_obliquity", "pelvis_tz", "lumbar_bending", "lumbar_rotation"))
        (x, _), _, _ = load_pickle(kwargs["file"])
        n = int(model.coordinates.n)
        half = np.concatenate([np.asarray(x.q), np.asarray(x.qd)], axis=1)
        perm = np.asarray(get_symmetry_indices(model))[: 2 * n]
        sign = get_symmetry_signs(model, negate=negate)[: 2 * n]
        self.stride = np.concatenate([half, (sign * half[:, perm])[1:]], axis=0)  # the mirror image continues the half
        self.skip = [str(c).removeprefix("q_") for c in model.coordinates.names].index("pelvis_tx")
        self.n = n

    def _get_info(self):
        return {"name": "nearest_state", "description": "Distance of the last node to a running stride.",
                "required_variables": {"states": ["q", "qd"]}}

    def _fun(self):
        n, skip, beta, scale = self.n, self.skip, self.beta, self.qd_scale
        stride = jnp.asarray(self.stride)
        weights = jnp.ones(2 * n).at[skip].set(0.0).at[n:].mul(scale)
        last = self.settings["nnodes"] - 1

        def fun(states, globals_):
            end = jnp.concatenate([states.q[last], states.qd[last]])
            d = jnp.sum(weights * (stride - end) ** 2, axis=1)
            return (jnp.log(d.shape[0]) - jax.scipy.special.logsumexp(-beta * d)) / beta  # smooth minimum of d

        return fun

    def get_objfun(self):
        return jax.jit(self._fun())

    def get_gradient(self):
        return jax.jit(jax.grad(self._fun(), argnums=[0, 1]))


# %%
# Helpers for the start problem
# -----------------------------
# * ``widen_motion`` caps the speed of every joint at 12 rad/s and widens the range of the forward pelvis position.
# * ``pin_first_node`` fixes every state of node 0 (coordinates, speeds, muscle and contact states) to the static solution.
# * ``transition_guess`` is the initial guess: a smooth cubic curve from the set position to the first node of the running
#   stride, with the muscle and contact states blended.


def widen_motion(ocp, joint_speed=12.0, x_max=20.0, x_min=-2.0, coordinate="pelvis_tx", free=("pelvis_tx", "pelvis_ty", "pelvis_tz")):
    """Cap the joint speeds (rad/s, except the pelvis translations) and set the range of the forward pelvis position (m)."""
    names = [str(n).removeprefix("q_") for n in ocp.model.coordinates.names]
    capped = jnp.asarray([i for i, n in enumerate(names) if n not in free])
    ix = names.index(coordinate)
    lo, hi = ocp.settings["bounds"]["min"], ocp.settings["bounds"]["max"]
    ocp.settings["bounds"]["min"] = lo.replace(qd=jnp.asarray(lo.qd).at[:, capped].set(-joint_speed),
                                               q=jnp.asarray(lo.q).at[:, ix].set(x_min))
    ocp.settings["bounds"]["max"] = hi.replace(qd=jnp.asarray(hi.qd).at[:, capped].set(joint_speed),
                                               q=jnp.asarray(hi.q).at[:, ix].set(x_max))


def pin_first_node(ocp, solution_file):
    """Pin every state of node 0 exactly to a stored one-node solution and set the problem up again."""
    (x, _), _, _ = load_pickle(solution_file)
    for bound in ("min", "max"):
        fields = {name: getattr(ocp.settings["bounds"][bound], name).at[0].set(jnp.asarray(getattr(x[0], name)))
                  for name in ("q", "qd", "actuator_model", "gc_model")}
        ocp.settings["bounds"][bound] = ocp.settings["bounds"][bound].replace(**fields)
    ocp.setup()


def transition_guess(ocp, running_file, running_model, static_file, dur=1.2, speed=SPEED):
    """
    Initial guess from the set position to the first node of a running solution (and set the problem up again).

    Cubic Hermite curve in the coordinates (zero speed at the start, the running speeds at the end), smooth blend of the
    muscle and contact states. The hands keep the contact states of the set position.
    """
    (xr, _), _, _ = load_pickle(running_file)
    (xs, _), _, _ = load_pickle(static_file)
    model, nodes = ocp.model, int(ocp.settings["nnodes_dur"])
    names = [str(n).removeprefix("q_") for n in model.coordinates.names]
    fields = ("q", "qd", "gc_model", "actuator_model")
    first = {f: np.asarray(getattr(xs, f))[0] for f in fields}
    end = {f: np.asarray(getattr(xr, f))[0].copy() for f in fields}
    gc_end = np.array(first["gc_model"], dtype=float)
    run_names = list(running_model.contact_model.state_vector)
    for j, n in enumerate(model.contact_model.state_vector):
        if n in run_names:
            gc_end[j] = end["gc_model"][run_names.index(n)]
    end["gc_model"] = gc_end
    end["q"][names.index("pelvis_tx")] = 0.5 * dur * speed   # the mean of the speeds 0 and ``speed`` over the guess

    s = np.linspace(0.0, 1.0, nodes)[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    q = h00 * first["q"] + h10 * dur * first["qd"] + h01 * end["q"] + h11 * dur * end["qd"]
    qd = (d00 * first["q"] + d10 * dur * first["qd"] + d01 * end["q"] + d11 * dur * end["qd"]) / dur
    blend = 3 * s**2 - 2 * s**3
    mix = lambda f: first[f] + blend * (end[f] - first[f])
    guess = ocp.initial_guess_states.replace(q=jnp.asarray(q), qd=jnp.asarray(qd), gc_model=jnp.asarray(mix("gc_model")),
                                             actuator_model=jnp.asarray(mix("actuator_model")))
    bounds = ocp.settings["bounds"]
    guess = guess.replace(**{f: jnp.clip(getattr(guess, f), getattr(bounds["min"], f), getattr(bounds["max"], f))
                             for f in fields})
    ocp.initial_guess_states = guess
    ocp.initial_guess_globals = biosym_states.Globals(dur=dur, speed=0.5 * speed, h=jnp.zeros((0,)))
    ocp.setup()


# %%
# Step 1: the set position
# ------------------------
# The static problem has one node, the equilibrium of the dynamics and a very small effort (weight 0.01). The
# coordinates are free inside ranges around the imagined posture, so the solver optimises the kinematics. The fitted
# posture is the start of the solve; ``make_pose_guess`` equilibrates the muscles and fills the contact states.

static_file = os.path.join(RESULTS, "sprint_static_summary.pkl")
if FULL:
    os.chdir(ROOT)  # paths inside the biosym YAML files are relative to the repository root
    static = Collocation(write_yaml(STATIC, "sprint_static.yaml"))
    guess = make_pose_guess(static.model, static.settings, static.initial_guess_states,
                            place_on_ground(static.model, IMAGINED))
    static.x0 = states_dict_to_x(guess, None)
    save_summary(summarize_solution(static, static.solve()), static_file)

# %%
# Load on the wrists
# ------------------
# The bars show the vertical contact force of each body in body weights. Both hands must carry load, otherwise the
# athlete would not rest on the wrists. The check fails if a wrist carries less than 5 % of the body weight.

static_summary = load_summary(static_file)
if static_summary:
    plot_summary(static_summary, title="Set position")
    load = dict(zip(static_summary["bodies"], static_summary["vertical"][0]))
    print({body: round(float(f), 3) for body, f in load.items()})
    assert min(load["hand_r"], load["hand_l"]) > 0.05, f"a wrist is unloaded: {load}"
    plt.show()

# %%
# Step 2: fast running
# --------------------
# Half a stride of running at 5.6 m/s, the setup of the 3D running example (cost of transport, learned state prior,
# arm effort, heel-strike variance, last node = mirror image of the first) at a higher speed and a shorter half cycle.
# The first node of this stride, and its mirror image, are the states the start tries to reach.

running_file = os.path.join(RESULTS, "sprint_running_summary.pkl")
if FULL:
    os.chdir(ROOT)
    running = Collocation(running_config())
    save_summary(summarize_solution(running, running.solve()), running_file)

running_summary = load_summary(running_file)
if running_summary:
    plot_summary(running_summary, title=f"Running at {SPEED} m/s")
    plt.show()

# %%
# Step 3: the start
# -----------------
# The start problem has 100 nodes and a free duration between 0.1 s and 1.5 s. Its terms:
#
# * ``DurationObjective`` (weight 1): the duration itself, as short as possible.
# * ``NearestStateObjective`` (weight 50): the last node has to be at *some* state of the running stride.
# * ``effort_term`` on the muscles and on the arm torques (weight 0.03 each, in the setup file).
# * ``widen_motion``: joint speeds are capped at 12 rad/s and the forward pelvis range is widened to 20 m.
# * ``pin_first_node``: every state of node 0 is fixed to the static solution, so the start is exactly the set position.
#
# The initial guess is a smooth transition from the set position to the running state (``transition_guess``).


def build_start():
    """The sprint start problem: setup file, objectives, node 0 pinned to the set position, transition guess."""
    start = Collocation(write_yaml(START, "sprint_start.yaml"))
    start.objective.add_objective(DurationObjective, 1.0, {})
    widen_motion(start, joint_speed=12.0, x_max=20.0)
    start.objective.add_objective(NearestStateObjective, 50.0, {"file": RUNNING_SOLUTION})
    pin_first_node(start, STATIC_SOLUTION)
    transition_guess(start, RUNNING_SOLUTION, load_model(os.path.join(MODEL_DIR, "sipp_runmad.yaml"), compile_eom=False),
                     STATIC_SOLUTION)
    return start


start_file = os.path.join(RESULTS, "sprint_start_summary.pkl")
if FULL:
    os.chdir(ROOT)
    start = build_start()
    save_summary(summarize_solution(start, start.solve()), start_file)

# %%
# Result
# ------
# Left: the pelvis speed (the dotted line is the speed of the running stride). Middle: the vertical force on the hands
# and on the feet. Right: the pelvis height and the horizontal position.

summary = load_summary(start_file)
if summary:
    names, q = summary["coordinates"], summary["q"]
    t = np.linspace(0.0, summary["dur"], q.shape[0])
    tx = q[:, names.index("pelvis_tx")]
    speed = np.gradient(tx, t)
    bodies, force = summary["bodies"], summary["vertical"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    axes[0].plot(t, speed, color="k")
    axes[0].axhline(SPEED, color="0.6", ls=":", label=f"running stride, {SPEED} m/s")
    axes[0].set(xlabel="time [s]", ylabel="pelvis speed in x [m/s]", title=f"peak {speed.max():.2f} m/s")
    axes[0].legend(frameon=False)
    for group, color in (("hand", "tab:green"), ("toes", "tab:blue"), ("calcn", "tab:orange")):
        cols = [i for i, b in enumerate(bodies) if b.startswith(group)]
        axes[1].plot(t, force[:, cols].sum(axis=1), color=color, label={"hand": "hands", "toes": "toes", "calcn": "heels"}[group])
    axes[1].set(xlabel="time [s]", ylabel="vertical force [BW]", title="contact")
    axes[1].legend(frameon=False)
    axes[2].plot(t, q[:, names.index("pelvis_ty")], color="0.3", label="pelvis height [m]")
    axes[2].plot(t, tx, color="tab:red", label="pelvis x [m]")
    axes[2].set(xlabel="time [s]", title="pelvis")
    axes[2].legend(frameon=False)
    fig.suptitle(f"Sprint start in {summary['dur']:.2f} s, IPOPT status {summary['status']}, {summary['solve_seconds'] / 60:.0f} min")
    plt.show()

# %%
# Look at it
# ----------
# The 3D viewer plays the stored solution in the browser (``BIOSYM_EXAMPLE_VIEW=1``).

if os.environ.get("BIOSYM_EXAMPLE_VIEW") == "1" and os.path.exists(START_SOLUTION):
    from biosym.results.viewer3d import view_solution

    os.chdir(ROOT)
    view_solution(load_model(MODEL_FILE, compile_eom=False), START_SOLUTION, cycles=1, title="Sprint start")
