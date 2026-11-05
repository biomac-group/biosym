
"""
Builds contact model(s) from:
  - XML contact file (the yaml-referenced <ground_contact_model> format),
    via get_from_xml(file_path)
  - OpenSim parsed data (parser.data["contact_geometries"] + ["forces"]),
    via get_from_osim(contact_geometries, forces).

Both paths normalize into the same intermediate form -- a list of contact
groups, each (force_law_name, pairs, params) -- then assemble BaseContact
instances. One group -> the single instance; several -> a MultiContact wrapper,
so model.py always sees one gc_model.

Extension points are three tables near the top:
  _GEOMETRY_BUILDERS   : geometry type name      -> builder(geo_dict)
  _OSIM_FORCE_HANDLERS : OpenSim Force type name -> handler(force_dict, geo_objs) -> [groups]
  _FORCE_LAWS          : force-law name          -> constructor(pairs, params)
Adding a geometry, an OpenSim contact-force type, or a force law is a single
registration in the relevant table -- no control-flow edits.

Defaults:
  - geometry type missing (xml)      -> ContactPoint
  - no surface/ground in a group     -> a ContactHalfSpace at global zero
  - no force law named (xml only)    -> SpringDamper
  - OSIM geometries with no force    -> inert (no model), matching OpenSim semantics

Importing the geometry classes here also triggers the @register_penetration
decorators (via the contact_geometries package __init__), so the penetration
registry is populated before any pair's penetration() is used.
"""

import xml.etree.ElementTree as ET

import numpy as np

from biosym.model.contact import base_contact, base_geometry, implicit_contact, multi_contact
from biosym.model.contact.contact_geometries import *
from biosym.model.contact.contact_models import *


# ----------------------------------------------------------------------
# Geometry types that act as the "surface" side of a pair (the `other` arg to
# penetration()). Everything else (points, spheres) is a "feature".
# NOTE: any future surface geometry (e.g. mesh, height field) is added here.
# ----------------------------------------------------------------------
_SURFACE_CLASSES = (contact_halfspace.ContactHalfSpace,)


# ----------------------------------------------------------------------
# Geometry builders: type name -> function(geo_dict) -> BaseGeometry.
# A builder owns the knowledge of which fields its geometry needs. Both the
# xml and osim readers normalize their raw entries into the same geo_dict shape
# (name, type, parent_body, location/pos, orientation, parameters) and call
# _make_geometry, so this table is the single place geometry construction lives.
# NOTE: new contact geometry implementations are registered here.
# ----------------------------------------------------------------------
def _build_point(geo):
    return contact_point.ContactPoint(geo["name"], geo["parent_body"], pos=geo["pos"])

def _build_sphere(geo):
    return contact_sphere.ContactSphere(
        geo["name"], geo["parent_body"], pos=geo["pos"],
        radius=float(geo["parameters"]["radius"]),
    )

def _build_halfspace(geo):
    return contact_halfspace.ContactHalfSpace(
        geo["name"], geo["parent_body"], pos=geo["pos"], orientation=geo["orientation"],
    )

_GEOMETRY_BUILDERS = {
    "ContactPoint": _build_point,
    "ContactSphere": _build_sphere,
    "ContactHalfSpace": _build_halfspace,
}

# Default geometry type when a source leaves it unspecified.
_DEFAULT_GEOMETRY_TYPE = "ContactPoint"


# ----------------------------------------------------------------------
# Force laws: name -> constructor(pairs, params_dict) -> BaseContact.
# NOTE: any new contact force law is registered here.
# ----------------------------------------------------------------------
_FORCE_LAWS = {
    "huntcrossley": lambda pairs, p: contact_huntcrossley.HuntCrossley(pairs, **p),
    "springdamper": lambda pairs, p: contact_springdamper.SpringDamper(pairs, **p),
}

# Force law assumed by the xml format when none is named in the file.
_XML_DEFAULT_FORCE_LAW = "springdamper"


# ----------------------------------------------------------------------
# Stateful GC models: type name -> constructor(xml_root, body_weight) -> BaseContact.
# For GC models that don't fit the pairs/geometry force-law pipeline above
# (e.g. models with their own decision-variable states, like an implicit
# contact-force model), selected via <ground_contact_model type="..."> instead
# of the per-feature `force_law` attribute. Empty by default; populated at
# runtime via register_contact_model, so a user can plug in a custom GC model
# without editing this module.
# ----------------------------------------------------------------------
_STATEFUL_MODELS = {}


def register_contact_model(type_name, constructor):
    """
    Register a custom stateful GC model, selected by
    `<ground_contact_model type="type_name">` in a contact XML file.

    Parameters
    ----------
    type_name : str
        The `type` attribute value that selects this model.
    constructor : callable(xml_root) -> BaseContact
        Builds the model from the parsed `<ground_contact_model>` XML
        element. Body weight isn't known yet at this point (it depends on
        the model's compiled mass constants) -- model.py calls
        `gc_model.process_eom(model, body_weight=...)` right after
        construction, same as every other GC model.

    Must be called before load_model(...) parses a YAML/XML referencing
    `type_name` -- get_from_xml resolves the type at parse time, and a GC
    model's state count is baked into the symbolic model / JAX-compiled
    functions during model construction, so it can't be swapped in afterward.
    """
    _STATEFUL_MODELS[type_name] = constructor


# ----------------------------------------------------------------------
# Shared geometry / pairing helpers
# ----------------------------------------------------------------------
def _normalize_geo_dict(raw):
    """Bring a raw geometry entry (from either source) to the common shape the
    builders expect, filling defaults for absent fields."""
    return {
        "name": raw["name"],
        "type": raw.get("type") or _DEFAULT_GEOMETRY_TYPE,
        "parent_body": raw.get("parent_body") or raw.get("parent") or raw.get("body"),
        "pos": raw.get("location", raw.get("pos", [0.0, 0.0, 0.0])),
        "orientation": raw.get("orientation", [0.0, 0.0, 0.0]),
        "parameters": raw.get("parameters", {}),
    }


def _make_geometry(raw):
    """Construct a BaseGeometry from a raw geometry dict (xml or osim), via the
    builder registered for its type. Unknown/empty type -> the default builder."""
    geo = _normalize_geo_dict(raw)
    builder = _GEOMETRY_BUILDERS.get(geo["type"])
    if builder is None:
        raise NotImplementedError(
            f"Contact geometry type '{geo['type']}' (geometry '{geo['name']}') "
            f"is not supported. Register it in _GEOMETRY_BUILDERS."
        )
    return builder(geo)


def _default_ground():
    """Horizontal ground half-space at global zero. orientation [0,0,-pi/2]
    rotates OpenSim's local +X normal up to +Y."""
    return contact_halfspace.ContactHalfSpace(
        "default_ground", "ground_frame", pos=[0.0, 0.0, 0.0],
        orientation=[0.0, 0.0, -np.pi / 2],
    )


def _make_pairs(geometries):
    """Split a group's geometries into features and surfaces and form
    (feature, surface) pairs. No surface -> default ground at zero."""
    surfaces = [g for g in geometries if isinstance(g, _SURFACE_CLASSES)]
    features = [g for g in geometries if not isinstance(g, _SURFACE_CLASSES)]
    if not features:
        raise ValueError("Contact group has no feature geometries to apply forces to.")
    if not surfaces:
        surfaces = [_default_ground()]
    return [(f, s) for f in features for s in surfaces]

# ----------------------------------------------------------------------
# Public entry points
# ----------------------------------------------------------------------
def get_from_xml(file_path, body_weight=None):
    """Build the contact model from XML contact file. body_weight is
    accepted for backward compatibility but unused (scaling happens in
    SpringDamper.process_eom).

    If the root <ground_contact_model> carries a `type` attribute matching a
    model registered via register_contact_model, that constructor is used
    directly (bypassing the pairs/geometry force-law pipeline below, which
    stateful GC models generally don't fit)."""
    root = ET.parse(file_path).getroot()
    stateful_constructor = _STATEFUL_MODELS.get(root.get("type"))
    if stateful_constructor is not None:
        return stateful_constructor(root)
    contact = _assemble(_parse_xml(file_path))
    application_point = root.get("application_point")
    if application_point is not None:
        # where the contact force acts: "contact" (default, midway into the overlap) or "center" (the sphere centre, as in
        # the BioMAC toolbox); see BaseContact
        value = application_point.strip().lower()
        if value not in ("contact", "center"):
            raise ValueError(f"application_point must be 'contact' or 'center', got {application_point!r}")
        for member in getattr(contact, "models", None) or [contact]:
            member.application_point = value
    if str(root.get("implicit", "false")).lower() in ("true", "1", "yes"):
        # contact forces as decision variables tied to the law by constraints (see implicit_contact)
        contact = implicit_contact.ImplicitContact(contact, velocity=root.get("contact_velocity", "instantaneous"),
                                                   states=root.get("contact_states", "wrench"),
                                                   cop_bound=float(root.get("cop_bound", 1.0)))
    return contact


def get_from_osim(contact_geometries, forces, body_weight=None):
    """Build the contact model(s) from OpenSim parsed data. body_weight unused."""
    return _assemble(_parse_osim(contact_geometries, forces))

# ----------------------------------------------------------------------
# XML parsing. The legacy <ground_contact_model> stores geometries as
# <contact_point> children with shared <default> attributes, and (in the legacy
# format) names no force law. This reader generalizes that: each child element's
# tag-or-"type"-attribute selects the geometry, a "force_law" attribute (on the
# root or per element) selects the law, and per-element force parameters are
# read from the remaining attributes. Absent type -> point; absent law ->
# the xml default (spring-damper).
# ----------------------------------------------------------------------
def _parse_xml(file_path):
    root = ET.parse(file_path).getroot()

    default_el = root.find("default/contact_point")
    defaults = default_el.attrib if default_el is not None else {}

    # Root-level force law, if the file names one; else the xml default.
    root_force_law = root.get("force_law", _XML_DEFAULT_FORCE_LAW)

    # Geometry-bearing children: any element except the <default> block. We read
    # the element tag as a hint but let an explicit "type" attribute win, so
    # both <contact_point .../> and <geometry type="ContactSphere" .../> work.
    entries = []  # (geometry, force_law_name, force_params_tuple)
    for el in root:
        if el.tag == "default":
            continue
        name = el.get("name")
        if name is None:
            raise ValueError("Each contact element must have a name.")

        def attr(key, fallback=None):
            return el.get(key, defaults.get(key, fallback))

        gtype = el.get("type") or _tag_to_geometry_type(el.tag)
        pos_str = attr("pos", "0 0 0")
        raw_geo = {
            "name": name,
            "type": gtype,
            "parent_body": attr("body"),
            "pos": [float(x) for x in pos_str.split()],
            "orientation": [float(x) for x in attr("orientation", "0 0 0").split()],
            "parameters": {"radius": attr("radius")} if attr("radius") else {},
            # NOTE: Other parameters (for different contact geoms) should be added here; 
            # it would be better to use Osim model to add contact geoms
        }
        geometry = _make_geometry(raw_geo)

        # A surface geometry carries no force; only features do.
        if isinstance(geometry, _SURFACE_CLASSES):
            entries.append((geometry, None, None))
            continue

        force_law = el.get("force_law", root_force_law)
        params = _read_xml_force_params(force_law, attr)
        entries.append((geometry, force_law, params))

    if not any(law is not None for _, law, _ in entries):
        raise ValueError("No feature contact geometries found in the contact file.")

    # Group features by (force_law, params); surfaces ride along in every group
    # so _make_pairs can pair against them (or default ground if none present).
    surfaces = [g for g, law, _ in entries if law is None]
    groups = []
    by_key = {}
    for geometry, law, params in entries:
        if law is None:
            continue
        by_key.setdefault((law, params), []).append(geometry)

    for (law, params), feats in by_key.items():
        pairs = _make_pairs(feats + surfaces)
        groups.append((law, pairs, dict(params)))
    return groups

# NOTE: could maybe change that if the yaml file names change to ContactPoint
def _tag_to_geometry_type(tag):
    """Map a legacy xml element tag to a geometry type name. 'contact_point' is
    the historical tag; anything else is assumed already a type name."""
    return "ContactPoint" if tag == "contact_point" else tag

def _read_xml_force_params(force_law, attr):
    """Read a feature's force parameters from xml attributes, as a hashable
    tuple of (name, value) pairs (so groups can be keyed on it). Each force law
    declares which attributes it reads.
    NOTE: when a new force law becomes selectable from xml, add its reader here."""
    if force_law == "springdamper":
        return (
            ("k", float(attr("k", 1.0))),
            ("b", float(attr("b", 0.0))),
            ("mu", float(attr("mu", 0.0))),
        )
    if force_law == "huntcrossley":
        return (
            ("stiffness", float(attr("stiffness", attr("k", 1.0)))),
            ("dissipation", float(attr("dissipation", 0.0))),
            ("static_friction", float(attr("static_friction", attr("mu", 0.0)))),
            ("dynamic_friction", float(attr("dynamic_friction", attr("mu", 0.0)))),
            ("viscous_friction", float(attr("viscous_friction", 0.0))),
            ("transition_velocity", float(attr("transition_velocity", 0.01))),
        ) + tuple(
            # Smoothing constants; absent means the model-scaled defaults of
            # HuntCrossley.process_eom. Present, they override those defaults.
            (key, float(attr(key))) for key in ("eps_depth", "eps_diss", "grad_bias") if attr(key) is not None
        )
    raise ValueError(
        f"Force law '{force_law}' is not readable from xml. Add a reader in "
        f"_read_xml_force_params (and register the law in _FORCE_LAWS)."
    )


# ----------------------------------------------------------------------
# OpenSim parsing. Each OpenSim Force type that represents contact gets a
# handler that knows that type's parameter layout and returns contact groups.
# Geometries with no force referencing them are inert (OpenSim semantics), so
# no model is invented for them -- only a diagnostic.
# NOTE: a new OpenSim contact-force type is supported by writing a handler and
# registering it in _OSIM_FORCE_HANDLERS. No other edit needed.
# ----------------------------------------------------------------------
def _resolve_geometries(geo_names, geo_objs, force_name, referenced):
    geos = []
    for gn in geo_names:
        if gn not in geo_objs:
            raise ValueError(f"{force_name} references unknown geometry '{gn}'.")
        geos.append(geo_objs[gn])
        referenced.add(gn)
    return geos


def _handle_huntcrossley(force, geo_objs, referenced):
    """Read an OpenSim HuntCrossleyForce into contact groups. This function is
    where the HuntCrossleyForce XML layout (its ContactParametersSet, the
    space-separated geometry list, the per-parameter-set coefficients) is
    known."""
    fparams = force.get("parameters", {})
    pset = fparams.get("HuntCrossleyForce_ContactParametersSet", {})
    transition_velocity = float(fparams.get("transition_velocity", 0.01))

    groups = []
    for grp in pset.get("objects", []):
        geos = _resolve_geometries(grp["geometry"].split(), geo_objs, force.get("name"), referenced)
        pairs = _make_pairs(geos)
        params = {
            "stiffness": float(grp["stiffness"]),
            "dissipation": float(grp["dissipation"]),
            "static_friction": float(grp["static_friction"]),
            "dynamic_friction": float(grp["dynamic_friction"]),
            "viscous_friction": float(grp["viscous_friction"]),
            "transition_velocity": transition_velocity,
        }
        groups.append(("huntcrossley", pairs, params))
    return groups


def _handle_smooth_sphere_half_space(force, geo_objs, referenced):
    """Read an OpenSim SmoothSphereHalfSpaceForce (one sphere on one half space,
    Hertz + Hunt-Crossley) into a Hunt-Crossley group.

    Mapped: stiffness (plane-strain modulus), dissipation, the three friction
    coefficients, transition_velocity, and hertz_smoothing (as the depth
    smoothing length 1 / hertz_smoothing). Not mapped: hunt_crossley_smoothing and
    constant_contact_force; biosym smooths the dissipation factor with its own
    constant (``eps_diss``).
    """
    p = force.get("parameters", {})
    names = [p["socket_sphere"].split("/")[-1], p["socket_half_space"].split("/")[-1]]
    geos = _resolve_geometries(names, geo_objs, force.get("name"), referenced)
    params = {
        "stiffness": float(p["stiffness"]),
        "dissipation": float(p["dissipation"]),
        "static_friction": float(p["static_friction"]),
        "dynamic_friction": float(p["dynamic_friction"]),
        "viscous_friction": float(p["viscous_friction"]),
        "transition_velocity": float(p.get("transition_velocity", 0.01)),
    }
    if "hertz_smoothing" in p:
        params["eps_depth"] = 1.0 / float(p["hertz_smoothing"])
    return [("huntcrossley", _make_pairs(geos), params)]


_OSIM_FORCE_HANDLERS = {
    "HuntCrossleyForce": _handle_huntcrossley,
    "SmoothSphereHalfSpaceForce": _handle_smooth_sphere_half_space,
}


def _parse_osim(contact_geometries, forces):
    geo_objs = {g["name"]: _make_geometry(g) for g in contact_geometries}

    groups = []
    referenced = set()
    for force in forces:
        handler = _OSIM_FORCE_HANDLERS.get(force.get("type"))
        if handler is None:
            continue  # not a contact force (actuators, etc.) -- ignore
        groups.extend(handler(force, geo_objs, referenced))

    # OpenSim semantics: geometries no force references are inert. Don't invent
    # a model; just report them.
    unreferenced = [
        n for n, g in geo_objs.items()
        if n not in referenced and not isinstance(g, _SURFACE_CLASSES)
    ]
    if unreferenced:
        print(
            "contact_parser: these contact geometries are not referenced by any "
            f"contact force and are inert (no force applied): {unreferenced}"
        )
    # One force per sphere is how OpenSim lists them; forces with the same law and
    # parameters form a single batched model here.
    merged = {}
    for law, pairs, params in groups:
        key = (law, tuple(sorted(params.items())))
        merged.setdefault(key, (law, [], params))[1].extend(pairs)
    return list(merged.values())


# ----------------------------------------------------------------------
# Assembly
# ----------------------------------------------------------------------
def _assemble(groups):
    if not groups:
        raise ValueError("No contact models could be built from the provided data.")
    models = [_FORCE_LAWS[name](pairs, params) for name, pairs, params in groups]
    return models[0] if len(models) == 1 else multi_contact.MultiContact(models)
