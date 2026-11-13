"""
Initial guess of a 3D standing problem from the learned state prior.

The routine starts from a random seed and produces a physically consistent standing state for a model with muscles and
an implicit contact law (for example the shipped ``sipp_runmad`` model):

1. draw a random standing pose and random foot forces (zero joint velocities) and optimise both on the learned state prior
   (the BiomechPriorVAE reconstruction NLL, :mod:`biosym.utils.state_prior`);
2. find the pelvis height at which the contact law carries one body weight vertically;
3. equilibrate the muscles at that pose (fibre lengths at force equilibrium, activation 0.02);
4. fill the contact states with the contact law's forces at the pose.

:func:`make_prior_guess` runs the four steps and returns the guess as a structured ``States`` together with the
diagnostics. Every random draw comes from ``numpy.random.default_rng(seed)``, so a seed is reproducible.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from biosym.ocp.utils.initial_guess import _with_contact_states  # noqa: E402
from biosym.utils import state_prior  # noqa: E402

# Activation every muscle is seeded at before the equilibrium solve: quiet standing needs a few percent, and a = 0
# makes the force-length term vanish.
SEED_ACTIVATION = 0.02
# Bracket of the normalised fibre length searched by the equilibrium bisection.
LCE_MIN, LCE_MAX = 0.3, 2.5
# Pelvis heights searched for the standing equilibrium [m].
HEIGHT_MIN, HEIGHT_MAX, HEIGHT_STEP = 0.3, 1.5, 0.01
# Bounds of the foot-force features [Fy_r, Flat_r, Fy_l, Flat_l] in body weights during the pose optimisation.
FORCE_BOUNDS = ((0.0, 1.5), (0.0, 0.5), (0.0, 1.5), (0.0, 0.5))
# Range the random start forces are drawn from, same order.
FORCE_START = ((0.2, 0.8), (0.0, 0.1), (0.2, 0.8), (0.0, 0.1))


def coordinate_names(model):
    """
    Names of the model's coordinates without the ``q_`` prefix.

    Parameters
    ----------
    model : BiosymModel
        Model with a ``coordinates.names`` list.

    Returns
    -------
    list of str
        Coordinate names in the order of the model's ``q`` vector.
    """
    return [str(n).removeprefix("q_") for n in model.coordinates.names]


def prior_columns(model, prior):
    """
    Locate the prior's coordinates in the model.

    Parameters
    ----------
    model : BiosymModel
        Model whose coordinates contain every coordinate of the prior.
    prior : dict
        Prior as returned by :func:`biosym.utils.state_prior.load_state_prior`.

    Returns
    -------
    tuple
        Positions of the prior coordinates in the model's coordinate vector (``numpy.ndarray`` of int) and the positions of
        the knee coordinates within the prior's coordinates (list of int).
    """
    names = coordinate_names(model)
    cols = np.array([names.index(n) for n in prior["coord_names"]], dtype=int)
    knees = [prior["coord_names"].index(n) for n in prior["knee_names"]]
    return cols, knees


def mapped_columns(model, coordinate_map, q_lo, q_hi, rng):
    """
    Find the coordinates a prior coordinate map depends on, the pelvis excluded.

    Parameters
    ----------
    model : BiosymModel
        Model of the standing problem.
    coordinate_map : callable
        One node's coordinate vector to the 23 prior coordinates (``state_prior_term.Objective.coordinate_map``).
    q_lo, q_hi : array-like of float
        Bounds of the model's coordinates; the dependence is probed at random points inside them.
    rng : numpy.random.Generator
        Source of the probe points.

    Returns
    -------
        Positions (``numpy.ndarray`` of int) of the non-pelvis coordinates with a nonzero derivative of the map.
    """
    jac = jax.jit(jax.jacfwd(coordinate_map))
    used = np.zeros(len(q_lo), dtype=bool)
    for _ in range(3):
        used |= np.any(np.abs(np.asarray(jac(jnp.asarray(rng.uniform(q_lo, q_hi))))) > 0, axis=0)
    names = coordinate_names(model)
    return np.array([i for i in np.flatnonzero(used) if not names[i].startswith("pelvis_")], dtype=int)


def optimise_pose_on_prior(model, q_lo, q_hi, rng, maxiter=500, prior=None, coordinate_map=None):
    """
    Optimise joint angles and foot forces on the learned state prior, with zero joint velocities.

    A random pose and random foot forces are drawn and then minimise the prior's reconstruction NLL over the prior's
    coordinates (within their bounds) and the four foot-force features ``[Fy_r, Flat_r, Fy_l, Flat_l]`` in body weights.
    Velocities are fixed at zero. Coordinates that are not part of the prior (the pelvis) are left at zero.

    Parameters
    ----------
    model : BiosymModel
        Model of the standing problem.
    q_lo, q_hi : array-like of float
        Bounds of all of the model's coordinates, in the model's coordinate order.
    rng : numpy.random.Generator
        Source of the random start.
    maxiter : int, optional
        L-BFGS-B iteration limit.
    prior : dict, optional
        Loaded prior; ``load_state_prior()`` when omitted.
    coordinate_map : callable, optional
        For a model whose coordinates are not the prior's: one node's coordinate vector to the 23 prior coordinates in
        the gait3d convention (``state_prior_term.Objective.coordinate_map`` of the model's prior objective). The
        optimisation then runs over the model's own coordinates the map depends on (`mapped_columns`); the others stay
        at zero. Default: the prior's coordinates by name.

    Returns
    -------
    dict
        ``q`` (full coordinate vector), ``force`` (the four force features), ``nll_start`` and ``nll_end``.
    """
    prior = prior if prior is not None else state_prior.load_state_prior()
    params, meta = prior["params"], prior["meta"]
    n_prior = len(prior["coord_names"])
    knees = [prior["coord_names"].index(k) for k in prior["knee_names"]]
    sign = np.ones(n_prior)
    sign[knees] = -1.0       # the prior counts knee flexion positive
    n_q = len(coordinate_names(model))
    if coordinate_map is None:
        cols, _ = prior_columns(model, prior)

        def to_prior(q_cols):
            return q_cols
    else:
        cols = mapped_columns(model, coordinate_map, q_lo, q_hi, rng)

        def to_prior(q_cols):
            return coordinate_map(jnp.zeros(n_q, dtype=q_cols.dtype).at[jnp.asarray(cols)].set(q_cols))
    n = len(cols)
    lo = np.concatenate([np.asarray(q_lo)[cols], [b[0] for b in FORCE_BOUNDS]])
    hi = np.concatenate([np.asarray(q_hi)[cols], [b[1] for b in FORCE_BOUNDS]])

    def nll(v):
        features = jnp.concatenate([to_prior(v[:n]) * sign, jnp.zeros(n_prior), v[n:]])
        return state_prior.nll_per_node(features[None, :], params, meta)[0]

    value_and_grad = jax.jit(jax.value_and_grad(nll))

    def fun(v):
        f, g = value_and_grad(jnp.asarray(v))
        return float(f), np.asarray(g, dtype=float)

    x_start = rng.uniform(lo, hi)
    x_start[n:] = rng.uniform([b[0] for b in FORCE_START], [b[1] for b in FORCE_START])
    res = minimize(fun, x_start, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), options={"maxiter": maxiter})
    q = np.zeros(len(coordinate_names(model)))
    q[cols] = res.x[:n]
    return {"q": q, "force": res.x[n:], "nll_start": float(fun(x_start)[0]), "nll_end": float(res.fun)}


def vertical_force_function(model):
    """
    Build the total vertical contact force of the contact law at rest as a function of the pose.

    The implicit contact model exposes its law as ``model.gc_model.law``; the force of every contact sphere is summed.

    Parameters
    ----------
    model : BiosymModel
        Model with an implicit contact model.

    Returns
    -------
    callable
        Jitted function of the coordinate vector returning the total vertical force in body weights.
    """
    node = model.default_states
    constants = model.default_constants

    @jax.jit
    def vertical(q):
        state = node.replace(q=q, qd=jnp.zeros_like(node.qd))
        return jnp.sum(model.gc_model.law(state, constants, model)[:, 1])

    return vertical


def solve_pelvis_height(vertical, q, height_index, target=1.0, tol=1e-6):
    """
    Find the pelvis height at which the contact law carries ``target`` body weights.

    The vertical force falls monotonically with the pelvis height, so an upward scan brackets the crossing and bisection
    refines it.

    Parameters
    ----------
    vertical : callable
        From :func:`vertical_force_function`, or any function of the coordinate vector.
    q : numpy.ndarray
        Coordinate vector; its pelvis height entry is replaced.
    height_index : int
        Position of ``pelvis_ty`` in ``q``.
    target : float, optional
        Total vertical force in body weights.
    tol : float, optional
        Relative tolerance of the force.

    Returns
    -------
    tuple of float
        Height [m] and the force reached [body weights].

    Raises
    ------
    RuntimeError
        If the force does not cross ``target`` between ``HEIGHT_MIN`` and ``HEIGHT_MAX``.
    """
    def force_at(height):
        qq = np.array(q, dtype=float)
        qq[height_index] = height
        return float(vertical(jnp.asarray(qq)))

    low = high = None
    for height in np.arange(HEIGHT_MIN, HEIGHT_MAX, HEIGHT_STEP):
        if force_at(float(height)) >= target:
            low = float(height)
        elif low is not None:
            high = float(height)
            break
    if low is None or high is None:
        raise RuntimeError(f"the contact law does not cross {target} body weights for pelvis_ty in "
                           f"[{HEIGHT_MIN}, {HEIGHT_MAX}] m")
    for _ in range(100):
        mid = 0.5 * (low + high)
        force = force_at(mid)
        if abs(force - target) < tol * target:
            return mid, force
        low, high = (mid, high) if force > target else (low, mid)
    mid = 0.5 * (low + high)
    return mid, force_at(mid)


def muscle_model(model):
    """
    Find the Hill-type member of the model's actuator model.

    Parameters
    ----------
    model : BiosymModel
        Model with an ``actuator_model`` (single or composite).

    Returns
    -------
    object or None
        The actuator that provides ``muscle_equations``, ``None`` for a model without muscles.
    """
    actuator = getattr(model, "actuator_model", None)
    for member in getattr(actuator, "models", None) or ([actuator] if actuator is not None else []):
        if hasattr(member, "muscle_equations"):
            return member
    return None


def equilibrate_muscles(model, q, activation=SEED_ACTIVATION, n_iter=80):
    """
    Find the fibre lengths at which every muscle is in force equilibrium at pose ``q``.

    The residual of the single-node constraint, ``(F_see - F_ce - F_pee) / F_max`` at zero fibre velocity, falls
    monotonically with the fibre length and depends only on the muscle's own length, so all muscles are bisected in
    lockstep.

    Parameters
    ----------
    model : BiosymModel
        Model with a Hill-type muscle member.
    q : numpy.ndarray
        Coordinate vector.
    activation : float, optional
        Activation and excitation every muscle is seeded at.
    n_iter : int, optional
        Bisection steps.

    Returns
    -------
    tuple
        The model's full ``actuator_model`` state vector (fibre lengths, activations, excitations; other members zero), the
        largest remaining residual in units of ``F_max``, and the fibre lengths.
    """
    muscles = muscle_model(model)
    n = muscles.n_actuators
    idx_lce, idx_a, idx_e = (np.asarray(muscles.idx[k]) for k in ("Lce", "a", "e"))
    f_max = np.asarray(muscles.muscle_constants["fmax"]).reshape(-1)
    template = model.default_states
    size = template.actuator_model.shape[0]

    def block(lce):
        b = np.zeros(size)
        b[idx_lce], b[idx_a], b[idx_e] = lce, activation, activation
        return b

    def residual(lce):
        state = template.replace(q=jnp.asarray(q), qd=jnp.zeros_like(template.qd), actuator_model=jnp.asarray(block(lce)))
        f_ce, f_see, f_pee = muscles.muscle_equations(state, jnp.zeros(n), model.default_constants, model)[:3]
        return np.asarray(f_see - f_ce - f_pee).reshape(-1) / f_max

    low, high = np.full(n, LCE_MIN), np.full(n, LCE_MAX)
    for _ in range(n_iter):
        mid = 0.5 * (low + high)
        positive = residual(mid) > 0             # the root lies at a longer fibre
        low, high = np.where(positive, mid, low), np.where(positive, high, mid)
    lce = 0.5 * (low + high)
    return block(lce), float(np.abs(residual(lce)).max()), lce


def seed_muscle_states(model, activation=SEED_ACTIVATION):
    """
    Actuator state vector with every muscle activation (and excitation, where the model has one) at ``activation``.

    For muscles without fibre-length states (rigid tendon, e.g. ``MujocoMuscle``), which need no equilibrium.

    Parameters
    ----------
    model : BiosymModel
        Model with an ``actuator_model``.
    activation : float, optional
        Activation and excitation every muscle is set to.

    Returns
    -------
        The model's full ``actuator_model`` state vector (other members zero).
    """
    muscles = muscle_model(model)
    block = np.zeros(model.actuator_model.get_n_states())
    start = getattr(muscles, "_state_start", 0)
    for key in ("a", "e"):
        if key in muscles.idx:
            block[start + np.asarray(muscles.idx[key])] = activation
    return block


def make_prior_guess(model, settings, guess_template, seed, verbose=True, coordinate_map=None):
    """
    Build the initial guess of one seed: pose on the prior, pelvis height, equilibrated muscles, contact forces.

    Parameters
    ----------
    model : BiosymModel
        Model with muscles and an implicit contact model (for example ``sipp_runmad``).
    settings : dict
        Processed collocation settings (``Collocation.settings`` or
        :func:`biosym.ocp.utils.settings.process_collocation_settings`); only the state bounds are used.
    guess_template : States
        One-node states of the right layout, for example ``Collocation.initial_guess_states``.
    seed : int
        Seed of ``numpy.random.default_rng``.
    verbose : bool, optional
        Print the stages.
    coordinate_map : callable, optional
        Map of the model's coordinates onto the prior's, for a model whose coordinates are not the prior's (see
        `optimise_pose_on_prior`).

    Returns
    -------
    dict
        ``states`` (the guess as ``States``), ``q``, ``force`` (the four foot-force features), ``height`` (pelvis_ty),
        ``vertical_force`` (body weights at that height), ``nll_start``, ``nll_end``, ``muscle_residual`` (in F_max),
        ``lce`` (fibre lengths) and ``coordinates`` (names).
    """
    log = print if verbose else (lambda message: None)
    bounds = settings["bounds"]
    q_lo, q_hi = np.asarray(bounds["min"].q)[0], np.asarray(bounds["max"].q)[0]
    act_lo, act_hi = np.asarray(bounds["min"].actuator_model)[0], np.asarray(bounds["max"].actuator_model)[0]
    names = coordinate_names(model)
    height_index = names.index("pelvis_ty")
    rng = np.random.default_rng(seed)

    pose = optimise_pose_on_prior(model, q_lo, q_hi, rng, coordinate_map=coordinate_map)
    log(f"seed {seed}: prior pose, NLL {pose['nll_start']:.3f} -> {pose['nll_end']:.3f}, "
        f"foot forces [Fy_r, Flat_r, Fy_l, Flat_l] = {np.round(pose['force'], 3)}")
    q = pose["q"]
    q[height_index], force = solve_pelvis_height(vertical_force_function(model), q, height_index, target=1.0)
    height = float(q[height_index])
    q = np.clip(q, q_lo, q_hi)
    log(f"seed {seed}: pelvis_ty {height:.4f} m carries {force:.4f} body weights")

    if "Lce" in getattr(muscle_model(model), "idx", {}):
        block, residual, lce = equilibrate_muscles(model, q)
        log(f"seed {seed}: muscles equilibrated, Lce in [{lce.min():.3f}, {lce.max():.3f}], "
            f"max |residual| {residual:.1e} F_max")
    else:       # no fibre states (rigid tendon): nothing to equilibrate
        block, residual, lce = seed_muscle_states(model), 0.0, None
        log(f"seed {seed}: muscles have no fibre states, activations set to {SEED_ACTIVATION}")
    block = np.clip(block, act_lo, act_hi)

    guess = guess_template.replace(q=jnp.asarray(q)[None], qd=jnp.zeros_like(guess_template.qd),
                                   actuator_model=jnp.asarray(block)[None],
                                   gc_model=jnp.zeros_like(guess_template.gc_model))
    guess = _with_contact_states(guess, model)
    return {"states": guess, "q": q, "force": pose["force"], "height": height, "vertical_force": force,
            "nll_start": pose["nll_start"], "nll_end": pose["nll_end"], "muscle_residual": residual, "lce": lce,
            "coordinates": names}
