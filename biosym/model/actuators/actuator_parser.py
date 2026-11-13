"""
Builds active-actuator model(s) from any source, normalizing into a common form.

Type names are used as registry keys exactly as they appear in their source
("CoordinateActuator", "TorqueActuator", "hill_2d"). The only translation is the
genuine MuJoCo-vs-OSIM naming difference: MuJoCo's "motor"/"general" map onto
"CoordinateActuator". Everything else passes through unchanged.

Registries, all keyed on type:
  _OSIM_READERS      : type -> reader(force_dict) -> reader output
  _XML_READERS       : type -> (child element tag(s), reader(el) -> reader output)
  _ACTUATOR_BUILDERS : type -> builder(items, joints, joint_names, defaults) -> BaseActuator

A reader's output need only match what that type's builder/constructor expects;
it does not have to be uniform across types. The coordinate/torque readers
produce flat dicts; the hill_2d reader passes the raw <muscle> elements straight
through, so Hill2d's existing constructor (joint_names, muscle_elements,
defaults) is used unchanged.

NOTE:
Adding support for a new actuator type means: register a builder, and register a
reader for each source that can produce it. No control-flow edits.

Passive torques are NOT built here -- they are always-on, derived from the
joints, and constructed directly in model.py as PassiveTorques(joints).
"""

import math
import os
import xml.etree.ElementTree as ET

from biosym.model.actuators.actuator_models import *
from biosym.model.actuators.multi_actuator import MultiActuator


def _control_bounds(p, default_bound=1.0):
    """Read OpenSim's control bounds and `optimal_force` of a coordinate or torque actuator.

    The state of such an actuator is its control ``u`` and the generalized force is ``u * optimal_force``
    (as in OpenSim and in the BioMAC toolbox, where ``u`` is bounded to +/-5 and ``optimal_force`` is 10 for the arms:
    torque = 10 u, at most 50 Nm). The bounds returned are therefore those of the control, and ``optimal_force`` is
    returned next to them and not folded into the bounds.

    OSIM CoordinateActuator/TorqueActuator elements very often leave
    min_control/max_control at OpenSim's own default of +/-infinity (relying on
    optimal_force alone as the "gain", with actual bounds left to whichever tool
    solves the problem) -- infinite bounds are useless for biosym's direct
    collocation, so a non-finite control bound falls back to a nominal
    +/-`default_bound` control range ("u = 1 gives optimal_force").

    Returns
    -------
    tuple
        ``(min control, max control, optimal_force)``.
    """
    scale = float(p.get("optimal_force", 1.0))
    min_c = float(p.get("min_control", -default_bound))
    max_c = float(p.get("max_control", default_bound))
    if not math.isfinite(min_c):
        min_c = -default_bound
    if not math.isfinite(max_c):
        max_c = default_bound
    return min_c, max_c, scale


# ----------------------------------------------------------------------
# Foreign source type names -> canonical type names. Names not listed pass
# through unchanged (OSIM names, and "hill_2d", are used as-is). This grows only
# when a new source uses a different name for an existing type (rare); a
# brand-new actuator type does not touch this table.
# ----------------------------------------------------------------------
_CANONICAL_TYPE = {
    "general": "CoordinateActuator",
    "motor":   "CoordinateActuator",
}

def _canonical(type_name):
    return _CANONICAL_TYPE.get(type_name, type_name)


# ----------------------------------------------------------------------
# OSIM readers: type -> function(force_dict) -> reader output.
# Each reader owns the knowledge of that force type's OSIM parameter layout.
# ----------------------------------------------------------------------
def _read_osim_coordinate(force):
    p = force.get("parameters", {})
    min_, max_, optimal_force = _control_bounds(p)
    return {
        "name": force.get("name"),
        "joint": p.get("coordinate"),
        "min": min_,
        "max": max_,
        "optimal_force": optimal_force,
    }

def _read_osim_torque(force):
    p = force.get("parameters", {})
    min_, max_, optimal_force = _control_bounds(p)
    return {
        "name": force.get("name"),
        "bodyA": p.get("bodyA"),
        "bodyB": p.get("bodyB"),
        "axis": _parse_axis(p.get("axis")),
        "torque_is_global": str(p.get("torque_is_global", "false")).lower() == "true",
        "min": min_,
        "max": max_,
        "optimal_force": optimal_force,
    }

def _read_osim_muscle(force):
    # Millard2012's constructor consumes the raw force dict directly (it needs
    # the full nested "parameters", including "_fitted_path" -- see
    # Millard2012.__init__), so this reader is a passthrough, same idea as
    # hill_2d's XML reader passing raw <muscle> elements straight through.
    # A muscle that needs a path and has none (fit_muscle_paths=False, or a muscle not fitted yet) is skipped with a
    # printed message (returning None), the same graceful skip as an unregistered/unbuildable type;
    # `BiosymModel.fit_muscle_paths` fits it afterwards.
    if "_fitted_path" not in force.get("parameters", {}) and muscle_needs_fitted_path(force.get("type")):
        print(f"actuator_parser: skipping muscle '{force.get('name')}' -- no fitted path data "
              f"(fit it with BiosymModel.fit_muscle_paths()).")
        return None
    return force


def muscle_class(type_name):
    """
    Class that builds the OpenSim muscle of a force type, honouring the ``muscle_model`` override.

    Parameters
    ----------
    type_name : str
        OpenSim force type (XML tag).

    Returns
    -------
        The muscle class, or None when the type is not a muscle of ``_OSIM_READERS``.
    """
    ctype = _canonical(type_name)
    if ctype == "Millard2012EquilibriumMuscle":
        return millard2012.Millard2012
    if ctype == "DeGrooteFregly2016Muscle":
        return degroote2016.DeGroote2016
    if ctype == "Thelen2003Muscle":
        return {"gait3d": gait3d_muscle.Gait3dMuscle, "degroote2016": degroote2016.DeGroote2016}.get(
            _MUSCLE_MODEL["name"], thelen2003.Thelen2003)
    return None


def muscle_needs_fitted_path(type_name):
    """
    Tell whether the muscle model built for an OpenSim force type requires a fitted path.

    Parameters
    ----------
    type_name : str
        OpenSim force type (XML tag) of the force.

    Returns
    -------
        The ``requires_fitted_path`` flag of the muscle class (`muscle_class`): True for Millard2012, Thelen2003 and
        DeGroote2016, False for ``Gait3dMuscle`` (its path is in its own data file) and for every force that is no muscle.
    """
    cls = muscle_class(type_name)
    return bool(getattr(cls, "requires_fitted_path", False))


def muscle_path_fit_needed(requires, force, cached=None):
    """
    Decide whether the path of one muscle has to be fitted.

    The rules: fit when the muscle model requires a path and the model definition holds none for it; do not fit when the
    model does not require one, or when the path is already there (in the force dict, or in the cached fits).

    Parameters
    ----------
    requires : bool
        Whether the muscle model requires a fitted path (`muscle_needs_fitted_path`).
    force : dict
        Force dict of the muscle (``name``, ``parameters``); a ``_fitted_path`` in ``parameters`` is a path it contains.
    cached : dict or None, optional
        Cached fits by muscle name; a muscle in it needs no fit.

    Returns
    -------
        True when the path has to be fitted.
    """
    if not requires:
        return False
    if "_fitted_path" in force.get("parameters", {}):
        return False
    return not (cached and force.get("name") in cached)

# Which muscle model the OpenSim `Thelen2003Muscle`s of a model are built as. By default the muscle the OpenSim file gives
# (`thelen2003.Thelen2003`, which warns that it is not suited for simulation). The model yaml overrides it with
# `additional_parameters.actuators: {muscle_model: gait3d}` (the `Gait3dMuscle` of the BioMAC-Sim-Toolbox; its data is made
# from the .osim and cached unless `muscle_data: file.npz` names a file, see `configure_from_cfg`, `gait3d_muscle_data`) or
# `{muscle_model: degroote2016}` (the smooth De Groote et al. muscle). Set before the file is parsed.
_MUSCLE_MODEL = {"name": None, "data": None}


def set_muscle_model(name=None, data=None):
    """Select the muscle model for OpenSim ``Thelen2003Muscle`` elements: None (default: Thelen), "gait3d" (with its data file) or
    "degroote2016"."""
    if name not in (None, "gait3d", "degroote2016"):
        raise ValueError(f"muscle_model must be 'gait3d', 'degroote2016' or absent, got {name!r}")
    _MUSCLE_MODEL["name"], _MUSCLE_MODEL["data"] = name, data


_STATE_BOUND_KEYS = ("lce_max", "activation_max", "excitation_max")


def configure_from_cfg(cfg, definition_file_yaml=None):
    """
    Apply the `additional_parameters.actuators` block of a model yaml before anything is parsed.

    Sets the muscle model (`muscle_model`, `muscle_data`; for `gait3d` the data is made when missing, see
    `gait3d_muscle_data`, optionally with `max_contraction_velocity`), the Millard2012 state bounds (`state_bounds`) and
    whether `MujocoMuscle` has MuJoCo's activation dynamics (`activation_dynamics`, default true).
    Both are class/module level, so an absent entry resets them to their defaults and nothing leaks between models.

    Parameters
    ----------
    cfg : dict or None
        Parsed model yaml, or None for models without one.
    definition_file_yaml : str or None
        Path of the model yaml; `muscle_data` is resolved relative to its directory.
    """
    muscles_cfg = ((cfg or {}).get("model", {}).get("additional_parameters", {}) or {}).get("actuators", {}) or {}
    bounds = {"lce_max": 1.8, "activation_max": 1.0, "excitation_max": 1.0}
    bounds.update(muscles_cfg.get("state_bounds") or {})
    unknown = set(bounds) - set(_STATE_BOUND_KEYS)
    if unknown:
        raise ValueError(f"additional_parameters.actuators.state_bounds: unknown keys {sorted(unknown)}")
    millard2012.Millard2012.state_bounds = {k: float(v) for k, v in bounds.items()}
    # MujocoMuscle: MuJoCo's activation dynamics with an excitation state (default), or a free activation
    mujoco_muscle.MujocoMuscle.activation_dynamics = bool(muscles_cfg.get("activation_dynamics", True))
    data = None
    if muscles_cfg.get("muscle_model") == "gait3d":
        data = _gait3d_muscle_data(cfg, muscles_cfg, definition_file_yaml)
    elif "muscle_data" in muscles_cfg and definition_file_yaml:
        data = os.path.join(os.path.dirname(definition_file_yaml), muscles_cfg["muscle_data"])
    set_muscle_model(muscles_cfg.get("muscle_model"), data)


def _gait3d_muscle_data(cfg, muscles_cfg, definition_file_yaml):
    """
    Muscle data file of a `muscle_model: gait3d` model, made when it does not exist.

    ``muscle_data`` absent or ``auto``: the managed cache (`gait3d_muscle_data.ensure`), fitted from the model's ``.osim``
    over the passive ranges of the yaml's joints and refitted when the model or the ranges change. ``muscle_data: file.npz``:
    that file (relative to the yaml), used as it is when it exists and made there when it does not.
    """
    from biosym.model.actuators import gait3d_muscle_data

    if not definition_file_yaml:
        raise ValueError("muscle_model: gait3d needs a model yaml (it names the .osim and the fit ranges).")
    yaml_dir = os.path.dirname(definition_file_yaml)
    model_cfg = cfg["model"]
    osim = os.path.join(yaml_dir, model_cfg["name"])
    ranges = gait3d_muscle_data.fit_ranges(model_cfg.get("additional_parameters", {}).get("joints"))
    vmax = float(muscles_cfg.get("max_contraction_velocity", gait3d_muscle_data.MAX_SHORTENING_VELOCITY))
    explicit = muscles_cfg.get("muscle_data")
    if explicit in (None, "auto"):
        return str(gait3d_muscle_data.ensure(osim, None, ranges, vmax))
    path = os.path.join(yaml_dir, explicit)
    if not os.path.exists(path):
        gait3d_muscle_data.ensure(osim, path, ranges, vmax)
    return path


_OSIM_READERS = {
    "CoordinateActuator":            _read_osim_coordinate,
    "TorqueActuator":                _read_osim_torque,
    # Both equilibrium muscle models consume the raw force dict, so they share
    # the passthrough reader; only their constitutive curves differ.
    "Millard2012EquilibriumMuscle":  _read_osim_muscle,
    "Thelen2003Muscle":              _read_osim_muscle,
    "DeGrooteFregly2016Muscle":      _read_osim_muscle,
}


# ----------------------------------------------------------------------
# XML readers: type -> (child element tag(s), function(el) -> reader output).
# The child tag(s) say which elements under the actuator block belong to this
# type, so the XML loop stays type-agnostic.
# ----------------------------------------------------------------------
def _read_xml_coordinate(el):
    # MuJoCo <motor>/<general>: the control is bounded by ctrlrange and the generalized force is gear * control. Without a
    # ctrlrange, min/max are the bounds of the generalized force itself (gear 1).
    ctrlrange = el.get("ctrlrange")
    gear = float(el.get("gear", 1.0))
    if ctrlrange is not None:
        cmin, cmax = (float(x) for x in ctrlrange.split())
    else:
        cmin, cmax, gear = float(el.get("min", -1e4)), float(el.get("max", 1e4)), 1.0
    return {"name": el.get("name"), "joint": el.get("joint"), "min": cmin, "max": cmax, "optimal_force": gear}

def _read_xml_mujoco_muscle(el):
    """
    Read one ``<mujoco_muscle>`` element into the muscle dict `MujocoMuscle` takes.

    Attributes: ``name``, ``fmax``, ``lengthrange`` (two values), and optionally ``range``, ``lmin``, ``lmax``,
    ``vmax``, ``fpmax``, ``fvmax``, ``tact``, ``tdeact``. Attributes left out are filled from the file's
    ``<default><mujoco_muscle>`` by the builder, else MuJoCo's defaults apply. The path is a child
    ``<path length0= coords= lower= upper= exponents= coeffs=>``: the length with the crossed coordinates at zero, the
    crossed coordinates, their fitted ranges, the exponents (``n_terms x n_coords``, row-major) and the coefficients of
    the polynomial in the coordinates.
    """
    path = el.find("path")
    if path is None:
        raise ValueError(f"<mujoco_muscle name='{el.get('name')}'> has no <path>.")
    coords = (path.get("coords") or "").split()
    coeffs = [float(x) for x in (path.get("coeffs") or "").split()]
    exponents = [int(x) for x in (path.get("exponents") or "").split()]
    k = len(coords)
    if len(exponents) != k * len(coeffs):
        raise ValueError(f"<mujoco_muscle name='{el.get('name')}'>: {len(exponents)} exponents for {len(coeffs)} terms "
                         f"of {k} coordinates.")
    lower = [float(x) for x in (path.get("lower") or "").split()]
    upper = [float(x) for x in (path.get("upper") or "").split()]
    fit = {"L0": float(path.get("length0")), "coords": coords, "q0": [0.0] * k,
           "exponents": [exponents[t * k:(t + 1) * k] for t in range(len(coeffs))], "coeffs": coeffs,
           "ranges": {c: [lo, hi] for c, lo, hi in zip(coords, lower, upper)}}
    params = {"_fitted_path": fit}
    for key, value in el.attrib.items():
        if key == "name":
            continue
        values = [float(x) for x in value.split()]
        params[key] = values if key in ("lengthrange", "range", "bias_range") else values[0]
    return {"name": el.get("name"), "parameters": params}


def _build_mujoco_muscle(items, joints, joint_names, defaults):
    """Build a `MujocoMuscle` from the read elements, filling attributes they leave out from ``<default>``."""
    if _MUSCLE_MODEL["name"] is not None:
        raise ValueError(f"additional_parameters.actuators.muscle_model: {_MUSCLE_MODEL['name']!r} replaces the muscles of "
                         "OpenSim models only. The muscles of a MuJoCo model are MujocoMuscle (rigid tendon, MuJoCo's "
                         "curves) and cannot be rerouted to another muscle model: remove muscle_model from the yaml.")
    fill = {}
    element = defaults.find("mujoco_muscle") if defaults is not None else None
    if element is not None:
        fill = _read_xml_mujoco_muscle_defaults(element)
    items = [{**m, "parameters": {**fill, **m["parameters"]}} for m in items]
    return mujoco_muscle.MujocoMuscle(items, joint_names)


def _read_xml_mujoco_muscle_defaults(el):
    """Attributes of a ``<default><mujoco_muscle>`` element as parameter values."""
    out = {}
    for key, value in el.attrib.items():
        values = [float(x) for x in value.split()]
        out[key] = values if key in ("lengthrange", "range", "bias_range") else values[0]
    return out


_XML_READERS = {
    "CoordinateActuator": (("motor", "general"), _read_xml_coordinate),
    # hill_2d's reader passes the raw <muscle> element straight through, since
    # Hill2d's unchanged constructor consumes the elements directly.
    "hill_2d":            (("muscle",),          lambda el: el),
    "mujoco_muscle":      (("mujoco_muscle",),   _read_xml_mujoco_muscle),
}


# ----------------------------------------------------------------------
# Builders: type -> builder(items, joint_names, defaults) -> BaseActuator.
# The buildable set is exactly these keys. Coordinate/torque builders ignore
# joint_names/defaults; hill_2d uses all three.
# NOTE: register any new actuator implementation here.
# ----------------------------------------------------------------------
_ACTUATOR_BUILDERS = {
    "CoordinateActuator":            lambda items, joints, jn, defaults: coordinate_actuator.CoordinateActuator(items),
    "TorqueActuator":                lambda items, joints, jn, defaults: torque_actuator.TorqueActuator(items, joints),
    "hill_2d":                       lambda items, joints, jn, defaults: hill2d.Hill2d(jn, items, defaults),
    "Millard2012EquilibriumMuscle":  lambda items, joints, jn, defaults: millard2012.Millard2012(items, jn),
    "Thelen2003Muscle":              lambda items, joints, jn, defaults: _build_osim_thelen(items, jn),
    "DeGrooteFregly2016Muscle":      lambda items, joints, jn, defaults: degroote2016.DeGroote2016(items, jn),
    "mujoco_muscle":                 _build_mujoco_muscle,
}


def _build_osim_thelen(items, joint_names):
    """Build the muscle for OpenSim `Thelen2003Muscle`s: as the file gives it (`Thelen2003`, which warns that it is not
    suited for simulation and names the override), or as the model yaml overrides it (`muscle_model`, see
    `set_muscle_model`)."""
    if _MUSCLE_MODEL["name"] == "gait3d":
        return gait3d_muscle.Gait3dMuscle(items, joint_names, _MUSCLE_MODEL["data"])
    if _MUSCLE_MODEL["name"] == "degroote2016":
        return degroote2016.DeGroote2016(items, joint_names)
    return thelen2003.Thelen2003(items, joint_names)


# ----------------------------------------------------------------------
# Public entry points
# ----------------------------------------------------------------------
def get_from_xml(source, joints=None, joint_names=None):
    """Build actuator(s) from a MuJoCo/standalone XML actuator block (an Element)
    or a path to an actuator XML file. `joints` is the flattened joint list,
    needed by TorqueActuator for body-chain resolution."""
    root = ET.parse(source).getroot() if isinstance(source, str) else source
    return _assemble(_parse_xml(root), joints, joint_names)


def get_from_osim(forces, joints, joint_names=None):
    """Build actuator(s) from the OpenSim parsed force set. `forces` is
    parser.data["forces"]; `joints` is parser.data["joints"], passed to actuators
    (TorqueActuator) that resolve body chains from it."""
    groups = _parse_osim(forces)
    if not groups:
        return None
    return _assemble(groups, joints, joint_names)


# ----------------------------------------------------------------------
# Readers (both type-agnostic loops over their registries)
# ----------------------------------------------------------------------
# Forces of an .osim that are not actuators because the contact parser builds them (contact.contact_parser).
_NON_ACTUATOR_FORCES = ("HuntCrossleyForce", "SmoothSphereHalfSpaceForce")


def _parse_osim(forces):
    groups = {}  # type -> list of reader outputs
    for force in forces:
        ctype = _canonical(force.get("type"))
        if ctype in _NON_ACTUATOR_FORCES:
            continue  # handled by another parser, nothing to report here
        if ctype not in _ACTUATOR_BUILDERS:
            print(f"actuator_parser: skipping force '{force.get('name')}' "
                  f"of type '{force.get('type')}' (not an actuator type we build).")
            continue
        reader = _OSIM_READERS.get(ctype)
        if reader is None:
            print(f"actuator_parser: actuator type '{ctype}' is buildable but has "
                  f"no OSIM reader yet; skipping force '{force.get('name')}'.")
            continue
        item = reader(force)
        if item is None:
            # Reader declined (e.g. a muscle without fitted path data yet);
            # it already printed why.
            continue
        groups.setdefault(ctype, []).append(item)
    # OSIM has no MuJoCo-style <default> block, so defaults is None per group.
    return [(ctype, items, None) for ctype, items in groups.items() if items]


def _parse_xml(root):
    defaults = root.find("default")   # root-level <default> block
    groups = {}  # type -> list of reader outputs

    # Build a reverse map: child tag -> (canonical type, reader). This lets us
    # read the type from each CHILD's tag (MuJoCo style: <general>/<motor>/
    # <muscle> directly under <actuator>, with no type on the wrapper).
    tag_to_type = {}
    for ctype, (tags, reader) in _XML_READERS.items():
        for tag in tags:
            tag_to_type[tag] = (ctype, reader)

    # If the ROOT declares a type (standalone-file style), we still support it:
    declared = _canonical(root.get("type") or "")
    for el in root:
        if el.tag == "default":
            continue
        # Prefer the child's own tag; fall back to the root-declared type.
        if el.tag in tag_to_type:
            ctype, reader = tag_to_type[el.tag]
        elif declared in _XML_READERS:
            ctype = declared
            _, reader = _XML_READERS[declared]
        else:
            raise ValueError(
                f"actuator_parser: actuator element <{el.tag}> has no XML reader. "
                f"Its tag isn't a known actuator tag and the root declares no "
                f"known type. Register the tag in _XML_READERS (and a builder in "
                f"_ACTUATOR_BUILDERS)."
            )
        groups.setdefault(ctype, []).append(reader(el))

    if not groups:
        raise ValueError(
            f"actuator_parser: no actuator elements found under <{root.tag}>."
        )

    # Carry the defaults block alongside each group so the builder can use it.
    return [(ctype, items, defaults) for ctype, items in groups.items()]


# ----------------------------------------------------------------------
# Helpers + assembly
# ----------------------------------------------------------------------
def _parse_axis(axis_val):
    """OSIM axis may be an 'x y z' string or already a list; normalize to a list."""
    if axis_val is None:
        return [0.0, 0.0, 1.0]
    if isinstance(axis_val, str):
        return [float(x) for x in axis_val.split()]
    return [float(x) for x in axis_val]


def _assemble(groups, joints, joint_names):
    """Build each (type, items, defaults) group into its actuator object. One
    group -> that object; several -> a MultiActuator wrapper."""
    if not groups:
        raise ValueError("No actuators could be built from the provided source.")
    models = [_ACTUATOR_BUILDERS[ctype](items, joints, joint_names, defaults)
              for ctype, items, defaults in groups]
    return models[0] if len(models) == 1 else MultiActuator(models)