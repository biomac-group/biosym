"""
Utilities for creating and loading initial guesses.
"""

import os
import cloudpickle
import numpy as np
import jax.numpy as jnp
from biosym.utils import states

def pose_from_osim(model):
    """Read a model's default coordinate values out of its OpenSim file.

    Returns {biosym coordinate name: value}, e.g. {"q_hip_r_rz": 0.5}. Only
    works for models backed by an .osim (model.osim_file is None otherwise).

    OpenSim coordinate names do not always match biosym's: a PinJoint's
    coordinate keeps its own name, but a PlanarJoint flattens into
    "<joint>_<coordinate>", so both spellings are tried.
    """
    osim_file = getattr(model, "osim_file", None)
    if osim_file is None:
        raise ValueError("pose_from_osim needs an OpenSim-backed model; this one has no .osim file.")
    import opensim as osim

    m = osim.Model(osim_file)
    m.initSystem()
    names = model.coordinates.names
    pose, unmatched = {}, []
    cs = m.getCoordinateSet()
    for i in range(cs.getSize()):
        coord = cs.get(i)
        cname = coord.getName()
        jname = coord.getJoint().getName()
        for candidate in (f"q_{cname}", f"q_{jname}_{cname}"):
            if candidate in names:
                pose[candidate] = float(coord.getDefaultValue())
                break
        else:
            unmatched.append(cname)
    if unmatched:
        print(f"pose_from_osim: no biosym coordinate matched {unmatched} (welded joints are expected here)")
    return pose

def set_pose(initial_guess_states, pose, model, verbose=True):
    """Write named coordinate values into an initial guess.

    `pose` maps coordinate names to values in radians (metres for slide
    joints); the "q_" prefix is optional. Every node gets the same value, which
    is what you want for a static guess. Returns the updated States -- assign
    it back, since States objects are immutable.
    """
    names = model.coordinates.names
    q = np.array(initial_guess_states.q, dtype=float)
    if q.ndim == 1:
        q = q[np.newaxis, :]

    for key, value in pose.items():
        bio = key if key.startswith("q_") else f"q_{key}"
        if bio not in names:
            raise KeyError(f"'{bio}' is not a coordinate of this model. Available: {names}")
        q[:, names.index(bio)] = float(value)

    if verbose:
        mv = model.variables
        for key in pose:
            bio = key if key.startswith("q_") else f"q_{key}"
            row = mv[(mv.type == "state") & (mv.name == bio)]
            lo, hi = float(row.xmin.iloc[0]), float(row.xmax.iloc[0])
            val = q[0, names.index(bio)]
            flag = "ok" if lo <= val <= hi else f"OUT OF RANGE [{lo:+.3f}, {hi:+.3f}]"
            print(f"  {bio:<26}{val:+10.5f}   {flag}")

    return initial_guess_states.replace(q=jnp.asarray(q))

def _with_contact_states(initial_guess_states, model):
    """Fill the states of an implicit contact model with the law's values at the guess (a guess file made without them
    has none), so that the contact constraints start satisfied."""
    contact = getattr(model, "gc_model", None)
    if contact is None or not hasattr(contact, "initial_gc_states") or initial_guess_states is None:
        return initial_guess_states
    gc = initial_guess_states.gc_model
    if gc is not None and np.shape(gc)[-1] == contact.get_n_states() and float(jnp.abs(jnp.asarray(gc)).max()) > 0.0:
        return initial_guess_states
    q = initial_guess_states.q
    filled = initial_guess_states.replace(gc_model=jnp.zeros((q.shape[0], contact.get_n_states())))
    return filled.replace(gc_model=contact.initial_gc_states(filled, model.default_constants, model))


def make_initial_guess(model, settings, initial_guess):
    initial_guess_states, initial_guess_globals = _make_initial_guess(model, settings, initial_guess)
    return _with_contact_states(initial_guess_states, model), initial_guess_globals


def _make_initial_guess(model, settings, initial_guess):
    """
    Set up the initial guess for the collocation problem.
    """
    initial_guess_states = None
    initial_guess_globals = None

    if initial_guess is None:
        initial_guess_states = states.concatenate(
            [model.opt_states] * settings["nnodes_dur"]
        )

    elif isinstance(initial_guess, dict):
        if initial_guess["type"] == "random":
            if isinstance(settings["bounds"]["min"], states.States):
                states_min = settings["bounds"]["min"]
                states_max = settings["bounds"]["max"]
                initial_guess_states = states.States(
                    **{
                        name: np.random.uniform(low=states_min[name], high=states_max[name], size=(states_max[name].shape))
                        for name in states_min.__dict__['names']
                    }
                )
            else: 
                raise NotImplementedError(
                    "Bounds for states must be provided as a States object when using random initial guess. This might not cover gait problems where this is a tuple"
                )
        elif initial_guess["type"] == "default":
            initial_guess_states = states.concatenate(
                [model.opt_states] * settings["nnodes_dur"]
            )
        elif initial_guess["type"] == "pose":
            # A named static pose, either given inline in the YAML under "pose"
            # or read from the model's .osim default coordinate values.
            initial_guess_states = states.concatenate(
                [model.opt_states] * settings["nnodes_dur"]
            )
            pose = initial_guess.get("pose")
            if pose is None or pose == "from_osim":
                pose = pose_from_osim(model)
            initial_guess_states = set_pose(initial_guess_states, pose, model)
        elif initial_guess["type"] == "mid":
            pass
        elif initial_guess["type"] == "from_file":
            print("Loading initial guess from file")
            ig_file = os.path.expanduser(initial_guess["file"])
            with open(ig_file, "rb") as f:
                (x, globals_), info, ig_settings = cloudpickle.load(f)
            if ig_settings["nnodes"] == 1:
                x = x[0]
                initial_guess_states = states.concatenate(
                    [x] * settings["nnodes_dur"]
                )
            elif ig_settings["nnodes"] == settings["nnodes"]:
                # If x is tuple, it will be (states, globals), otherwise it's just states
                if isinstance(x, tuple):
                    states_ig, globals_ig = x
                else:
                    states_ig = x
                    globals_ig = globals_
                initial_guess_states = states_ig
                if globals_ig is not None:
                    if not hasattr(globals_ig, "h"):
                        adaptive_h = settings["discretization"]["args"].get("adaptive_h", False)
                        h_init = jnp.ones((settings["nnodes_dur"] - 1,)) * globals_ig.dur / (settings["nnodes_dur"] - 1) if adaptive_h else jnp.zeros((0,))
                        initial_guess_globals = states.Globals(dur=globals_ig.dur, speed=globals_ig.speed, h=h_init)
                    else:
                        initial_guess_globals = globals_ig
                return initial_guess_states, initial_guess_globals
            else:
                if isinstance(x, tuple):
                    states_ig, globals_ig = x
                else:
                    states_ig = x
                    globals_ig = globals_
                initial_guess_states = states_ig.resample(settings["nnodes_dur"])
                if globals_ig is not None:
                    if not hasattr(globals_ig, "h"):
                        adaptive_h = settings["discretization"]["args"].get("adaptive_h", False)
                        h_init = jnp.ones((settings["nnodes_dur"] - 1,)) * globals_ig.dur / (settings["nnodes_dur"] - 1) if adaptive_h else jnp.zeros((0,))
                        initial_guess_globals = states.Globals(dur=globals_ig.dur, speed=globals_ig.speed, h=h_init)
                    else:
                        initial_guess_globals = globals_ig
                return initial_guess_states, initial_guess_globals
        else:
            raise ValueError(
                f"Invalid initial guess type: {initial_guess['type']}. Allowed types are 'random', 'default', 'mid', 'from_file', 'pose'."
            )
    elif isinstance(initial_guess, list):
        initial_guess_states = states.concatenate(initial_guess)
    elif isinstance(initial_guess, str):
        if initial_guess == "random":
            pass
        elif initial_guess == "default":
            initial_guess_states = states.concatenate(
                [model.opt_states] * settings["nnodes_dur"]
            )
        elif initial_guess == "mid":
            pass
    else:
        raise ValueError(
            "Invalid initial guess type. Must be dict, list, str, or None."
        )

    if settings["nnodes"] > 1:
        dur_mean = 1.0
        speed_mean = 1.0
        if "bounds" in settings:
            if "dur" in settings["bounds"]:
                dur_ = np.array(settings["bounds"]["dur"])
                if len(dur_) == 1:
                    dur_ = np.array([dur_, dur_])
                dur_mean = jnp.mean(dur_)
            if "speed" in settings["bounds"]:
                speed_ = np.array(settings["bounds"]["speed"])
                if len(speed_) == 1:
                    speed_ = np.array([speed_, speed_])
                speed_mean = jnp.mean(speed_)

        adaptive_h = settings["discretization"]["args"].get("adaptive_h", False)
        h_init = jnp.ones((settings["nnodes_dur"] - 1,)) * dur_mean / (settings["nnodes_dur"] - 1) if adaptive_h else jnp.zeros((0,))

        initial_guess_globals = states.Globals(
            dur=dur_mean,
            speed=speed_mean,
            h=h_init,
        )

    return initial_guess_states, initial_guess_globals
