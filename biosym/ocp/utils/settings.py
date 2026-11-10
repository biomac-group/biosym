"""
Utilities for processing and validating collocation settings.
"""

import numpy as np
import jax.numpy as jnp
from biosym.utils import states

# Half-width of the band used to pin a coordinate (bounds.fix), in the
# coordinate's own unit: 1e-4 rad = 0.0057 deg.
FIX_TOL = 1e-4
# Half-width of the band pinning node 0's forward translation, in metres.
ORIGIN_TOL = 1e-6


def flat_model_to_states(model, v, states_template=None):
    q_len = model.coordinates.n
    qd_len = model.speeds.n
    qdd_len = model.accs.n
    tau_len = model.tau.n
    ext_f_len = model.ext_forces.n
    ext_t_len = model.ext_torques.n
    
    i = 0
    q = v[i : i + q_len]
    i += q_len
    qd = v[i : i + qd_len]
    i += qd_len
    # qdd/tau/ext_forces/ext_torques are no longer free decision variables
    # (they're derived on the fly), so their bound values are unused here.
    i += qdd_len + tau_len + ext_f_len + ext_t_len

    if states_template is None:
        states_template = model.opt_states

    return states_template.replace(
        q=q,
        qd=qd,
    )


def process_collocation_settings(model, settings):
    """
    Process and validate collocation settings for optimal control problems.

    This function takes raw settings from configuration files or dictionaries
    and processes them into a standardized format suitable for collocation-based
    optimal control. It validates required keys, sets up discretization parameters,
    and handles data type conversions.

    Parameters
    ----------
    model : BiosymModel
        The biomechanical model for which settings are being processed.
    settings : dict
        Dictionary containing collocation method configuration including:
        - settings: solver parameters, nnodes, discretization
        - constraints: constraint specifications
        - objectives: objective function specifications
        - bounds: variable bounds for optimization

    Returns
    -------
    dict
        Processed and validated settings dictionary with additional computed
        fields like dtype conversions, node handling, and discretization setup.

    Raises
    ------
    ValueError
        If required settings keys are missing or invalid values are provided.

    Notes
    -----
    - Validates required configuration structure for collocation methods
    - Handles both single-node and multi-node (discretized) problems
    - Converts data types appropriately for JAX compatibility
    - Sets up adaptive time stepping if specified
    """
    # Assert that required settings are present
    required_keys = {
        "settings": ["model", "nnodes"],
        "constraints": [],
        "objectives": [],
        "bounds": [],
    }
    for key, value in required_keys.items():
        if key not in settings:
            raise ValueError(f"Missing required key: {key}")
        for sub_key in value:
            if sub_key not in settings[key]:
                raise ValueError(f"Missing required sub-key: {sub_key} in {key}")

    # Check nnodes is a positive integer
    settings["nnodes"] = settings["settings"]["nnodes"]

    # Nnodes handling
    if (
        not isinstance(settings["settings"]["nnodes"], int)
        or settings["settings"]["nnodes"] <= 0
    ):
        raise ValueError("nnodes must be a positive integer.")
    if settings["settings"]["nnodes"] > 1:  # Discretization is needed
        if "discretization" not in settings["settings"]:
            raise ValueError("Discretization settings are required when nnodes > 1.")

        settings["discretization"] = settings["settings"]["discretization"]
        # args are optional: mode "backward", vars "q", weight 1 and adaptive_h false are the defaults
        settings["discretization"]["args"] = settings["discretization"].get("args") or {}
        required_keys = ["type"]
        for key in required_keys:
            if key not in settings["settings"]["discretization"]:
                raise ValueError(f"Missing required discretization setting: {key}")
        # Allowed types:
        if settings["discretization"]["type"] not in ["euler", "rk4"]:
            raise ValueError(
                f"Invalid discretization type: {settings['discretization']['type']}. Allowed types are 'euler', 'rk4'."
            )
        if settings["discretization"]["type"] not in ["euler"]:
            raise NotImplementedError(
                f"Discretization type {settings['discretization']['type']} is not implemented yet."
            )

        # Add the discretization to the constraints:
        settings["constraints"].append(
            {
                "name": "discretization",
                "weight": settings["discretization"]["args"].get(
                    "weight", 1
                ),
                "args": settings["settings"]["discretization"].get("args", {}),
            }
        )
        settings["constraints"].append(
            {
                "name": "speed",
                "weight": settings["discretization"]["args"].get(
                    "weight", 1
                ),
                "args": settings["settings"]["discretization"].get("args", {}),
            }
        )

        if settings["discretization"]["args"].get("adaptive_h", False):
            settings["constraints"].append(
                {
                    "name": "adaptive_h",
                    "weight": settings["discretization"].get("weight", 1),
                    "args": None,
                }
            )
            # The initial guess needs to include h in this case, otherwise we leave it
            Warning(
                "Initial guess handling for adaptive step size is not implemented yet."
            )

        if any(
            constraint["name"] == "periodicity"
            for constraint in settings["constraints"]
        ):
            settings["nnodes_dur"] = settings["nnodes"] + 1
        else:
            settings["nnodes_dur"] = settings["nnodes"]

        # set globals and bounds for dur and speed, and verify inputs being set correctly
        if "speed" not in settings["bounds"]:
            raise ValueError(
                "Speed bounds are required for collocation with multiple nodes."
            )
        if "dur" not in settings["bounds"]:
            raise ValueError(
                "Duration bounds are required for collocation with multiple nodes."
            )
        if isinstance(settings["bounds"]["speed"], (int, float)):
            settings["bounds"]["speed"] = [
                settings["bounds"]["speed"],
                settings["bounds"]["speed"],
            ]
        if isinstance(settings["bounds"]["dur"], (int, float)):
            settings["bounds"]["dur"] = [
                settings["bounds"]["dur"],
                settings["bounds"]["dur"],
            ]
        if len(settings["bounds"]["speed"]) != 2 or len(settings["bounds"]["dur"]) != 2:
            raise ValueError(
                "Speed and duration bounds must be a list of two values [min, max]."
            )
        adaptive_h = settings["discretization"]["args"].get("adaptive_h", False)
        nn_con = settings["nnodes_dur"] - 1
        h_min = jnp.zeros((nn_con,)) if adaptive_h else jnp.zeros((0,))
        h_max = jnp.ones((nn_con,)) * settings["bounds"]["dur"][1] if adaptive_h else jnp.zeros((0,))

        settings["bounds"]["global_min"] = states.Globals(
            dur=settings["bounds"]["dur"][0], speed=settings["bounds"]["speed"][0], h=h_min
        )
        settings["bounds"]["global_max"] = states.Globals(
            dur=settings["bounds"]["dur"][1], speed=settings["bounds"]["speed"][1], h=h_max
        )
    else:
        settings["nnodes_dur"] = settings["nnodes"]

    states_variables = model.variables[model.variables.type == "state"]
    min_generic = flat_model_to_states(model, jnp.array(states_variables.xmin), model.opt_states)
    max_generic = flat_model_to_states(model, jnp.array(states_variables.xmax), model.opt_states)

    # Placeholders for gc and actuator model
    min_generic = min_generic.replace(
        actuator_model=min_generic.actuator_model - 1e3
    )
    max_generic = max_generic.replace(
        actuator_model=max_generic.actuator_model + 1e3
    )
    min_generic = min_generic.replace(
        gc_model=min_generic.gc_model - 1e3
    )
    max_generic = max_generic.replace(
        gc_model=max_generic.gc_model + 1e3
    )

    contact = getattr(model, "gc_model", None)
    if hasattr(contact, "state_bounds"):       # an implicit contact model bounds its own states
        lo, hi = contact.state_bounds()
        min_generic = min_generic.replace(gc_model=jnp.asarray(lo))
        max_generic = max_generic.replace(gc_model=jnp.asarray(hi))

    settings["bounds"]["min"] = states.concatenate(
        [min_generic] * settings["nnodes_dur"]
    )
    settings["bounds"]["max"] = states.concatenate(
        [max_generic] * settings["nnodes_dur"]
    )

    if settings["settings"]["nnodes"] == 1:  # Bounds on ddot and dot values set to zero
        for section in ["min", "max"]:
            qd_val = settings["bounds"][section].qd.at[0].set(
                jnp.zeros(model.speeds.n, dtype=float) + (1e-8 if section == "max" else -1e-8)
            )
            settings["bounds"][section] = settings["bounds"][section].replace(qd=qd_val)

    # ------------------------------------------------------------------
    # start_at_origin: pin node 0's forward translation at zero. Opt-in.
    # Forward position is a pure null direction: shifting the whole solution
    # along x changes no objective and no constraint. periodicity excludes it
    # (it must be free to advance), so without a pin the problem has an
    # exactly flat direction. Only node 0 is pinned; later nodes stay free.
    # Accepted values:
    #   false / absent   nothing is pinned (unchanged behaviour)
    #   true             pin the unique coordinate whose name ends in "_tx"
    #   "<coordinate>"   pin that coordinate, with or without the "q_" prefix,
    #                    for models that name their forward translation
    #                    differently
    # If the coordinate cannot be identified, a warning is printed and nothing
    # is pinned, so models without a forward translation still run.
    # ------------------------------------------------------------------
    origin = settings["bounds"].get("start_at_origin", False)
    if origin:
        coord_names = list(model.coordinates.names)
        if isinstance(origin, str):
            name = origin if origin.startswith("q_") else f"q_{origin}"
            found = [coord_names.index(name)] if name in coord_names else []
            wanted = f"'{name}'"
        else:
            found = [i for i, n in enumerate(coord_names) if n.endswith("_tx")]
            wanted = "a unique coordinate ending in '_tx'"
        if len(found) == 1:
            i = found[0]
            q_min = settings["bounds"]["min"].q.at[0, i].set(-ORIGIN_TOL)
            q_max = settings["bounds"]["max"].q.at[0, i].set(ORIGIN_TOL)
            settings["bounds"]["min"] = settings["bounds"]["min"].replace(q=q_min)
            settings["bounds"]["max"] = settings["bounds"]["max"].replace(q=q_max)
            print(f"bounds.start_at_origin: {coord_names[i]} pinned at 0 at node 0")
        else:
            print(f"bounds.start_at_origin: WARNING, could not find {wanted} "
                  f"(matches: {[coord_names[k] for k in found]}); nothing "
                  "pinned. Give the coordinate name explicitly, e.g. "
                  "start_at_origin: pelvis_tx")

    # ------------------------------------------------------------------
    # fix: per-coordinate pinning, at every node.
    # Independent of start_at_origin. (It previously sat inside that branch,
    # so any setup with start_at_origin: false -- the standing problem --
    # silently ignored `fix`.)
    # This exists to remove degrees of freedom whose determinant is not
    # mechanical. A neck angle is set by gaze, a tail by balance or signalling;
    # no cost built from joint torques and contact forces can predict either,
    # so leaving them free lets a term that has no business deciding them decide 
    # them anyway, and that error then propagates into the limbs through the 
    # shared equilibrium. Pinning is the smaller commitment.
    # ------------------------------------------------------------------
    fix = settings["bounds"].get("fix") or {}
    if fix:
        coord_names = list(model.coordinates.names)
        q_min = settings["bounds"]["min"].q
        q_max = settings["bounds"]["max"].q
        for key, value in fix.items():
            bio = key if key.startswith("q_") else f"q_{key}"
            if bio not in coord_names:
                raise ValueError(
                    f"bounds.fix: '{bio}' is not a coordinate of this model. "
                    f"Available: {coord_names}")
            i = coord_names.index(bio)
            val = float(value)
            lo, hi = float(jnp.min(q_min[:, i])), float(jnp.max(q_max[:, i]))
            if not lo - 1e-9 <= val <= hi + 1e-9:
                raise ValueError(
                    f"bounds.fix: {bio} = {val} lies outside the model range "
                    f"[{lo}, {hi}].")
            # A narrow band rather than an exact equality: IPOPT's barrier
            # needs an interior to push off.
            q_min = q_min.at[:, i].set(val - FIX_TOL)
            q_max = q_max.at[:, i].set(val + FIX_TOL)
            print(f"bounds.fix: {bio} pinned at {val}")
        settings["bounds"]["min"] = settings["bounds"]["min"].replace(q=q_min)
        settings["bounds"]["max"] = settings["bounds"]["max"].replace(q=q_max)

    # ------------------------------------------------------------------
    # coordinate_ranges: narrow the range of coordinates at every node. Keys are
    # coordinate names (with or without "q_") or fnmatch patterns such as
    # "hip_flexion_*"; values are [lower, upper] in rad, or in degrees with
    # bounds.coordinate_ranges_unit: deg (translations -- *_tx, *_ty, *_tz and
    # *_slide -- stay in metres either way). The model's own range is only ever
    # narrowed, never widened. Use `fix` to pin a coordinate to one value.
    # ------------------------------------------------------------------
    ranges = settings["bounds"].get("coordinate_ranges") or {}
    if ranges:
        import fnmatch

        factor = jnp.pi / 180.0 if settings["bounds"].get("coordinate_ranges_unit", "rad") == "deg" else 1.0
        coord_names = [c.removeprefix("q_") for c in model.coordinates.names]
        q_min = settings["bounds"]["min"].q
        q_max = settings["bounds"]["max"].q
        for pattern, (lo, hi) in ranges.items():
            hits = [i for i, n in enumerate(coord_names) if fnmatch.fnmatch(n, pattern.removeprefix("q_"))]
            if not hits:
                raise ValueError(f"bounds.coordinate_ranges: '{pattern}' matches no coordinate. "
                                 f"Available: {coord_names}")
            for i in hits:
                f = 1.0 if coord_names[i].endswith(("_tx", "_ty", "_tz", "_slide")) else factor
                new_lo = jnp.maximum(q_min[:, i], float(lo) * f)
                new_hi = jnp.minimum(q_max[:, i], float(hi) * f)
                if bool(jnp.any(new_lo > new_hi)):
                    raise ValueError(f"bounds.coordinate_ranges: [{lo}, {hi}] for {coord_names[i]} lies "
                                     "outside the model range.")
                q_min = q_min.at[:, i].set(new_lo)
                q_max = q_max.at[:, i].set(new_hi)
        settings["bounds"]["min"] = settings["bounds"]["min"].replace(q=q_min)
        settings["bounds"]["max"] = settings["bounds"]["max"].replace(q=q_max)
        print(f"bounds.coordinate_ranges: narrowed {len(ranges)} coordinate range(s)")

    if model.actuator_model.get_n_states() > 0:
        for bound in ["min", "max"]:
            settings["bounds"][bound] = settings["bounds"][bound].replace(
                actuator_model=jnp.tile(
                    model.actuator_model.bounds["states"][bound][jnp.newaxis, :],
                    (settings["nnodes_dur"], 1)
                ),
            )

    return settings
