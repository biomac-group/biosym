"""
Helpers of the sprint start example (examples/advanced/03_sprint_start.py).

Everything the example needs beyond the biosym package lives here: the sprint objective, the state prior that starts at
a given node, the guess of a pose and the pinning of node 0 to a stored solution. The biosym package is not changed.
"""
import os
from functools import partial

import cloudpickle
import jax
import jax.numpy as jnp
import numpy as np

from biosym.objectives import state_prior_term
from biosym.objectives.base_objective import BaseObjective
from biosym.ocp.utils.initial_guess import _with_contact_states
from biosym.ocp.utils.prior_guess import equilibrate_muscles, vertical_force_function

GRAVITY = 9.81


# ---------------------------------------------------------------------------------------------------------------------
# sprint objective
# ---------------------------------------------------------------------------------------------------------------------
class SprintObjective(BaseObjective):
    """
    Reward a fast and energetic start: the forward speed and the gain of mechanical energy over the last ``window`` nodes.

    The cost is ``-(mean(v_x) + energy_share * mean(E))`` over the last ``window`` nodes (a mean, so a single-node spike
    at the end does not pay).
    ``v_x`` is the forward velocity of the pelvis. ``E`` is the mechanical energy of the whole body per kilogram of body
    mass, measured from the start and divided by gravity, ``E = (v_com^2 / 2 + g (y_com - y_com,0)) / g``, i.e. the height
    in metres the centre of mass could reach: kinetic and potential energy gains both count.

    Parameters
    ----------
    model : BiosymModel
        Model with the coordinate ``pelvis_tx``.
    settings : dict
        Collocation settings (uses ``nnodes``).
    coordinate : str, optional
        Coordinate of the speed term. Default "pelvis_tx".
    window : int, optional
        Number of final nodes the speed and the energy are averaged over. Default 20.
    energy_share : float, optional
        Weight of the energy term relative to the speed term. Default 1.
    """

    def __init__(self, model, settings, **kwargs):
        self.model = model
        self.settings = settings
        names = [str(n).removeprefix("q_") for n in model.coordinates.names]
        self.index = names.index(str(kwargs.get("coordinate", "pelvis_tx")).removeprefix("q_"))
        self.window = int(kwargs.get("window", 20))
        self.energy_share = float(kwargs.get("energy_share", 1.0))
        constants = model.default_constants
        self.constants = constants.filter("model").to_array()
        self.mass = np.asarray(constants.mass, dtype=float)
        self.com = np.asarray(constants.com, dtype=float).reshape(-1, 3)

    def _get_info(self):
        return {
            "name": "sprint_objective",
            "description": "Peak forward speed and peak mechanical energy gain.",
            "required_variables": {"states": ["model"], "constants": ["model"]},
        }

    def _fun(self):
        kin, constants = self.model.gc_model._kin, self.constants
        mass, com = jnp.asarray(self.mass), jnp.asarray(self.com)
        info = dict(index=self.index, window=self.window, share=self.energy_share)

        def centre_of_mass(q):
            rotations, positions = kin.poses(q, constants)
            return jnp.sum(mass[:, None] * (positions + jnp.einsum("bij,bj->bi", rotations, com)), axis=0) / jnp.sum(mass)

        def energy(q, qd):
            position, velocity = jax.jvp(centre_of_mass, (q,), (qd,))
            return (0.5 * jnp.sum(velocity**2) + GRAVITY * position[1]) / GRAVITY

        return partial(objfun, settings=self.settings, info=info, energy=energy)

    def get_objfun(self):
        return jax.jit(self._fun())

    def get_gradient(self):
        return jax.jit(jax.grad(self._fun(), argnums=[0, 1]))


def objfun(states, globals_, settings, info, energy):
    """Negative mean of the forward speed plus the energy gain over the last nodes."""
    n, w = settings["nnodes"], info["window"]
    speed = states.qd[n - w:n, info["index"]]
    e = jax.vmap(energy)(states.q[:n], states.qd[:n])
    return -(jnp.mean(speed) + info["share"] * jnp.mean((e - e[0])[n - w:]))


# ---------------------------------------------------------------------------------------------------------------------
# state prior from a start node
# ---------------------------------------------------------------------------------------------------------------------
class StatePriorFrom(state_prior_term.Objective):
    """
    The learned state prior (``state_prior_term``) for the nodes from ``start_node`` on, with the hand contact left out of
    the foot forces.

    Parameters
    ----------
    start_node : int
        First node the prior counts for. Default 0.
    exclude : list of str
        Force names containing one of these strings are not foot forces. Default ``["hand"]``.
    """

    def __init__(self, model, settings, **kwargs):
        self._exclude = [str(e).lower() for e in kwargs.get("exclude", ["hand"])]
        super().__init__(model, settings, **kwargs)
        self.start_node = int(kwargs.get("start_node", 0))

    def _side_indices(self, names, tag):
        out = state_prior_term.Objective._side_indices(
            [("" if any(e in str(n).lower() for e in self._exclude) else n) for n in names], tag)
        return out

    def _get_info(self):
        info = super()._get_info()
        info["n_nodes"] = self.n_nodes - self.start_node
        return info

    def _fun(self):
        base = partial(state_prior_term.objfun, model=self.model, settings=self.obj_settings, info=self._get_info(),
                       prior=self.prior)
        start = self.start_node
        return lambda states, globals_: base(states[start:self.n_nodes], globals_)

    def get_objfun(self):
        return jax.jit(self._fun())

    def get_gradient(self):
        return jax.jit(jax.grad(self._fun(), argnums=[0, 1]))


# ---------------------------------------------------------------------------------------------------------------------
# guess of a pose and pinning of node 0
# ---------------------------------------------------------------------------------------------------------------------
def make_pose_guess(model, settings, guess_template, q):
    """
    One-node initial guess at a pose: muscles at force equilibrium and the contact states of the contact law.

    Parameters
    ----------
    model : BiosymModel
        Model with muscles and an implicit contact model.
    settings : dict
        Processed collocation settings; the state bounds clip the pose and the muscle states.
    guess_template : States
        One-node states of the right layout (``Collocation.initial_guess_states``).
    q : array-like of float
        Coordinate vector in the model's order.

    Returns
    -------
        ``States`` of one node (zero speeds) and the total vertical contact force of the law in body weights.
    """
    bounds = settings["bounds"]
    q = np.clip(np.asarray(q, dtype=float), np.asarray(bounds["min"].q)[0], np.asarray(bounds["max"].q)[0])
    force = float(vertical_force_function(model)(jnp.asarray(q)))
    block = equilibrate_muscles(model, q)[0]
    block = np.clip(block, np.asarray(bounds["min"].actuator_model)[0], np.asarray(bounds["max"].actuator_model)[0])
    guess = guess_template.replace(q=jnp.asarray(q)[None], qd=jnp.zeros_like(guess_template.qd),
                                   actuator_model=jnp.asarray(block)[None], gc_model=jnp.zeros_like(guess_template.gc_model))
    return _with_contact_states(guess, model), force


def pin_first_node(ocp, solution_file):
    """
    Pin every state of node 0 (coordinates, speeds, muscle and contact states) exactly to a stored one-node solution.

    The lower and the upper bound of node 0 are set to the stored values and the problem is set up again, so call this
    after all objectives are added.

    Parameters
    ----------
    ocp : Collocation
        The dynamic problem.
    solution_file : str
        Pickle written through ``settings.output.file`` of the static problem.
    """
    with open(os.path.expanduser(solution_file), "rb") as f:
        (x, _), _, _ = cloudpickle.load(f)
    first = x[0]
    for bound in ("min", "max"):
        fields = {}
        for name in ("q", "qd", "actuator_model", "gc_model"):
            target = getattr(ocp.settings["bounds"][bound], name)
            fields[name] = target.at[0].set(jnp.asarray(getattr(first, name)))
        ocp.settings["bounds"][bound] = ocp.settings["bounds"][bound].replace(**fields)
    ocp.setup()


def widen_motion(ocp, joint_speed=12.0, x_max=20.0, x_min=-2.0, coordinate="pelvis_tx", free=("pelvis_tx", "pelvis_ty", "pelvis_tz")):
    """
    Cap the joint speeds and widen the forward range of the pelvis. Call before ``pin_first_node`` (which sets up again).

    Parameters
    ----------
    ocp : Collocation
        The dynamic problem.
    joint_speed : float
        Bound on the speed of every coordinate except the pelvis translations, in rad/s. Default 12.
    x_max, x_min : float
        Range of the forward pelvis position in m.
    coordinate : str
        The forward coordinate.
    free : tuple of str
        Coordinates not capped (the pelvis translations).
    """
    names = [str(n).removeprefix("q_") for n in ocp.model.coordinates.names]
    capped = [i for i, n in enumerate(names) if n not in free]
    ix = names.index(coordinate)
    lo, hi = ocp.settings["bounds"]["min"], ocp.settings["bounds"]["max"]
    qd_lo = jnp.asarray(lo.qd).at[:, jnp.asarray(capped)].set(-joint_speed)
    qd_hi = jnp.asarray(hi.qd).at[:, jnp.asarray(capped)].set(joint_speed)
    ocp.settings["bounds"]["min"] = lo.replace(qd=qd_lo, q=jnp.asarray(lo.q).at[:, ix].set(x_min))
    ocp.settings["bounds"]["max"] = hi.replace(qd=qd_hi, q=jnp.asarray(hi.q).at[:, ix].set(x_max))


# ---------------------------------------------------------------------------------------------------------------------
# initial guess from a running solution
# ---------------------------------------------------------------------------------------------------------------------
def running_guess(ocp, running_file, running_model, static_file, run_start=50, x_start=1.3,
                  negate=("pelvis_rotation", "pelvis_obliquity", "pelvis_tz", "lumbar_bending", "lumbar_rotation")):
    """
    Initial guess of the start: the set position, a smooth transition and then a running stride.

    The stored running solution is a half stride. Its left/right mirror image continues it, which gives one full stride
    that is stretched in time to fill the nodes from ``run_start`` on. The nodes before are a cubic Hermite transition
    from the set position (zero speed) to the first running node (its speed); muscle and contact states are blended
    with a smooth step. Contact states of the hands, which the running model does not have, are those of the contact law.

    Parameters
    ----------
    ocp : Collocation
        The dynamic problem; its initial guess is replaced and the problem is set up again.
    running_file : str
        Pickle of the half-stride running solution (``States``, 3D model without hand contact).
    running_model : BiosymModel
        The model of the running solution (for the names of its states).
    static_file : str
        Pickle of the set position (one node).
    run_start : int, optional
        Node at which the stride starts. Default 50.
    x_start : float, optional
        Forward pelvis position at ``run_start`` in m. Default 1.3.
    negate : sequence of str
        Coordinates that change sign under the left/right mirror.
    """
    from biosym.constraints.periodicity import get_symmetry_indices, get_symmetry_signs
    from biosym.utils import states as st

    def load(path):
        with open(os.path.expanduser(path), "rb") as f:
            return cloudpickle.load(f)

    (xr, gr), _, _ = load(running_file)
    (xs, _), _, _ = load(static_file)
    model = ocp.model
    nodes = int(ocp.settings["nnodes_dur"])
    dur = float(np.mean(np.asarray(ocp.settings["bounds"]["dur"])))
    h = dur / (nodes - 1)

    # named node vector of the running solution, mirrored through the running model's own symmetry
    names = running_model.coordinates.names + running_model.speeds.names + list(running_model.contact_model.state_vector) \
        + list(running_model.actuator_model.state_vector)
    half = np.concatenate([np.asarray(xr.q), np.asarray(xr.qd), np.asarray(xr.gc_model), np.asarray(xr.actuator_model)], axis=1)
    perm = np.asarray(get_symmetry_indices(running_model))
    sign = get_symmetry_signs(running_model, negate=negate)
    ix = names.index("q_pelvis_tx")
    stride_x = half[-1, ix] - half[0, ix]
    other = sign * half[:, perm]
    other[:, ix] += stride_x
    stride = np.concatenate([half, other[1:]], axis=0)  # nodes of the full stride
    t_stride = 2.0 * float(gr.dur)
    n_run = nodes - run_start
    t_run = (n_run - 1) * h
    grid = np.linspace(0.0, 1.0, n_run) * (len(stride) - 1)
    run = np.stack([np.interp(grid, np.arange(len(stride)), stride[:, k]) for k in range(stride.shape[1])], axis=1)
    run[:, [names.index(n) for n in running_model.speeds.names]] *= t_stride / t_run  # stretched in time
    run[:, ix] += x_start - run[0, ix]

    # map the running vector onto the nodes of the sprint model (the hands have no running values)
    template = ocp.initial_guess_states
    qd_names, gc_names = model.speeds.names, list(model.contact_model.state_vector)
    act_names = list(model.actuator_model.state_vector)
    column = {n: k for k, n in enumerate(names)}

    def pick(wanted, fallback):
        out = np.array(fallback, dtype=float)
        for j, n in enumerate(wanted):
            if n in column:
                out[:, j] = run[:, column[n]]
        return out

    n_hold = nodes - n_run
    s_node = lambda a, b: np.concatenate([np.asarray(a), np.asarray(b)], axis=0)
    first = {f: np.asarray(getattr(xs, f))[0] for f in ("q", "qd", "gc_model", "actuator_model")}
    run_states = {
        "q": pick(model.coordinates.names, np.tile(first["q"], (n_run, 1))),
        "qd": pick(qd_names, np.tile(first["qd"], (n_run, 1))),
        "gc_model": pick(gc_names, np.tile(first["gc_model"], (n_run, 1))),
        "actuator_model": pick(act_names, np.tile(first["actuator_model"], (n_run, 1))),
    }
    # hands: contact states stay those of the set position (hands are in the air, so only the law's value counts)
    s = np.linspace(0.0, 1.0, n_hold + 1)[:-1, None]
    t_tr = n_hold * h
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    q0, v0, q1, v1 = first["q"], first["qd"], run_states["q"][0], run_states["qd"][0]
    q_tr = h00 * q0 + h10 * t_tr * v0 + h01 * q1 + h11 * t_tr * v1
    qd_tr = (d00 * q0 + d10 * t_tr * v0 + d01 * q1 + d11 * t_tr * v1) / t_tr
    blend = 3 * s**2 - 2 * s**3
    blended = lambda f: first[f] + blend * (run_states[f][0] - first[f])
    guess = template.replace(
        q=jnp.asarray(s_node(q_tr, run_states["q"])), qd=jnp.asarray(s_node(qd_tr, run_states["qd"])),
        gc_model=jnp.asarray(s_node(blended("gc_model"), run_states["gc_model"])),
        actuator_model=jnp.asarray(s_node(blended("actuator_model"), run_states["actuator_model"])))
    bounds = ocp.settings["bounds"]
    guess = guess.replace(**{f: jnp.clip(getattr(guess, f), getattr(bounds["min"], f), getattr(bounds["max"], f))
                             for f in ("q", "qd", "gc_model", "actuator_model")})
    ocp.initial_guess_states = guess
    ocp.initial_guess_globals = st.Globals(dur=dur, speed=float((run[-1, ix] - 0.0) / dur), h=jnp.zeros((0,)))
    ocp.setup()


# ---------------------------------------------------------------------------------------------------------------------
# scenario "reach the running state as fast as possible"
# ---------------------------------------------------------------------------------------------------------------------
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


def _load(path):
    with open(os.path.expanduser(path), "rb") as f:
        return cloudpickle.load(f)


def pin_last_node(ocp, running_file, free=("pelvis_tx",)):
    """
    Pin the coordinates and speeds of the last node to the first node of a running solution (a running state), except for
    the coordinates in ``free``. Call it before ``pin_first_node`` (which sets the problem up again).

    Parameters
    ----------
    ocp : Collocation
        The dynamic problem.
    running_file : str
        Pickle of the running solution; its first node is the end state.
    free : tuple of str
        Coordinates of the last node that stay free (the forward position).
    """
    (xr, _), _, _ = _load(running_file)
    names = [str(n).removeprefix("q_") for n in ocp.model.coordinates.names]
    pinned = [i for i, n in enumerate(names) if n not in free]
    q_end, qd_end = jnp.asarray(xr.q)[0], jnp.asarray(xr.qd)[0]
    for bound in ("min", "max"):
        b = ocp.settings["bounds"][bound]
        q = jnp.asarray(b.q).at[-1, jnp.asarray(pinned)].set(q_end[jnp.asarray(pinned)])
        ocp.settings["bounds"][bound] = b.replace(q=q, qd=jnp.asarray(b.qd).at[-1].set(qd_end))


def transition_guess(ocp, running_file, running_model, static_file, dur=1.2, speed=3.5):
    """
    Initial guess from the set position to the first node of a running solution: a cubic Hermite curve in the
    coordinates (zero speed at the start, the running speeds at the end), a smooth blend of the muscle and contact states.

    Parameters
    ----------
    ocp : Collocation
        The dynamic problem; its initial guess is replaced and the problem is set up again.
    running_file : str
        Pickle of the running solution.
    running_model : BiosymModel
        Model of the running solution (for the names of its contact states).
    static_file : str
        Pickle of the set position (one node).
    dur : float
        Duration of the guess in s. Default 1.2.
    speed : float
        Mean forward speed of the guess in m/s; sets the forward distance. Default 3.5.
    """
    from biosym.utils import states as st

    (xr, _), _, _ = _load(running_file)
    (xs, _), _, _ = _load(static_file)
    model, nodes = ocp.model, int(ocp.settings["nnodes_dur"])
    names = [str(n).removeprefix("q_") for n in model.coordinates.names]
    first = {f: np.asarray(getattr(xs, f))[0] for f in ("q", "qd", "gc_model", "actuator_model")}
    end = {f: np.asarray(getattr(xr, f))[0] for f in ("q", "qd", "gc_model", "actuator_model")}
    gc_end = np.array(first["gc_model"], dtype=float)  # the hands keep their set-position values
    run_names = list(running_model.contact_model.state_vector)
    for j, n in enumerate(model.contact_model.state_vector):
        if n in run_names:
            gc_end[j] = end["gc_model"][run_names.index(n)]
    end["gc_model"] = gc_end
    end["q"] = end["q"].copy()
    end["q"][names.index("pelvis_tx")] = 0.5 * dur * speed  # mean of the speeds 0 and 3.5 m/s over the guess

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
                             for f in ("q", "qd", "gc_model", "actuator_model")})
    ocp.initial_guess_states = guess
    ocp.initial_guess_globals = st.Globals(dur=dur, speed=0.5 * speed, h=jnp.zeros((0,)))
    ocp.setup()


class NearestStateObjective(BaseObjective):
    """
    Distance of the last node to the nearest state of a running stride: the end may be any phase of the stride.

    The stored half stride and its left/right mirror image give a full stride. The cost is the smooth minimum (over the
    stride nodes) of ``sum (q_end - q_k)^2 + qd_scale * sum (qd_end - qd_k)^2``, without the forward position. With a
    large weight it acts as "reach any state of the stride", and the duration objective makes it the fastest one.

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
        from biosym.constraints.periodicity import get_symmetry_indices, get_symmetry_signs

        self.model, self.settings = model, settings
        self.beta = float(kwargs.get("sharpness", 100.0))
        self.qd_scale = float(kwargs.get("qd_scale", 0.01))
        negate = kwargs.get("negate", ("pelvis_rotation", "pelvis_obliquity", "pelvis_tz", "lumbar_bending", "lumbar_rotation"))
        (x, _), _, _ = _load(kwargs["file"])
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
            return (jnp.log(d.shape[0]) - jax.scipy.special.logsumexp(-beta * d)) / beta  # smooth minimum of d, offset-free

        return fun

    def get_objfun(self):
        return jax.jit(self._fun())

    def get_gradient(self):
        return jax.jit(jax.grad(self._fun(), argnums=[0, 1]))
