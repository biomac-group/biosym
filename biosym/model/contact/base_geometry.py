"""
Abstract base class for contact geometries.

A "geometry" describes the shape and placement of a contact-capable
feature attached to a body (a point, sphere, half-space, mesh, ...). It is
solely responsible for:

- storing shape-specific parameters (radius, plane normal, etc.)
- recording where it sits: its parent body and its fixed offset (and, for a
  plane, its fixed normal) in that body's frame
- (optionally) reporting the geometric penetration/overlap against another
  geometry, when such a pairing is physically meaningful (e.g. a sphere
  against a half-space), including the point where the contact force acts

A geometry knows nothing about force laws. Stiffness, damping, and
friction coefficients, and the resulting force calculation, live in
BaseContact subclasses (biosym.model.contact.base_contact.BaseContact).

Everything here is numeric (JAX), not symbolic. Positions and velocities of
all geometries are evaluated together by the owning BaseContact from one
numeric pass over the body tree (biosym.model.contact.body_kinematics), and
the penetration rules below act on arrays holding every pair of one type at
once. Nothing is built per geometry, so adding geometries does not grow the
compiled code. See body_kinematics.py for why.

See Also
--------
    biosym.model.contact.contact_geometries.contact_point.ContactPoint
    biosym.model.contact.contact_geometries.contact_sphere.ContactSphere
    biosym.model.contact.contact_geometries.contact_halfspace.ContactHalfSpace
"""

from abc import ABC, abstractmethod

import jax.numpy as jnp
import numpy as np

# Registry mapping an ordered (feature_type_name, surface_type_name) pair to
# the function that computes that pair's penetration. Populated by the geometry
# subclass modules at import time via @register_penetration -- so the base class
# never imports its own subclasses (no circular imports) and no geometry needs
# to know about any other. The pairwise math for each pair lives in exactly one
# place.
_PENETRATION_RULES = {}

def register_penetration(type_a, type_b):
    """
    Decorator registering a penetration rule for an ordered pair of geometry
    types, identified by class name.

    The decorated function takes (a, b): two dicts of arrays describing n
    pairs at once, one dict per side, with keys::

        "pos"    (n, 3) reference point in the ground frame
        "vel"    (n, 3) velocity of the reference point in the ground frame
        "normal" (n, 3) the geometry's own normal in the ground frame
                        (only meaningful for planes; zeros otherwise)
        "radius" (n,)   shape radius (0 for points and planes)

    and returns the standard penetration dict of arrays: "depth" (n,),
    "normal_velocity" (n,), "tangential_velocity" (n, 3), "normal" (n, 3) and
    "contact_point" (n, 3). The penetration_decompose helper builds the dict.

    Lives in the geometry subclass modules, not here, e.g. in contact_sphere.py::

        @register_penetration("ContactSphere", "ContactHalfSpace")
        def _sphere_vs_plane(sphere, plane):
            return penetration_against_plane(sphere, plane)
    """
    def decorator(fn):
        _PENETRATION_RULES[(type_a, type_b)] = fn
        return fn
    return decorator


def get_penetration_rule(type_a, type_b):
    """The registered rule for an ordered pair of geometry type names."""
    rule = _PENETRATION_RULES.get((type_a, type_b))
    if rule is None:
        raise NotImplementedError(
            f"No penetration rule registered for {(type_a, type_b)}. Add one with "
            f"@register_penetration in the relevant geometry module."
        )
    return rule


# ----------------------------------------------------------------------
# Shared penetration math (batched over pairs). Formulas unchanged from the
# former symbolic implementation.
# ----------------------------------------------------------------------
def _dot(a, b):
    return jnp.sum(a * b, axis=-1)


def penetration_decompose(a, b, normal, depth, contact_point):
    """
    Shared tail of every penetration rule. Given the contact `normal` (unit
    vector pointing the way `a` gets pushed) and `depth` (positive when
    penetrating), split the relative velocity into its normal and tangential
    parts and assemble the standard dict.

    Note: the tangential velocity is that of a's reference point, not of the
    contact point. For a sphere rolling on a plane the two differ by
    omega x r (unchanged from the symbolic implementation).
    """
    relative_vel = a["vel"] - b["vel"]
    normal_speed = _dot(relative_vel, normal)          # rate of separation along normal
    return {
        "depth": depth,
        "angular_velocity": a["omega"],                 # of a's body, ground frame (n, 3)
        "normal_velocity": -normal_speed,               # positive => penetration increasing
        "tangential_velocity": relative_vel - normal_speed[:, None] * normal,
        "normal": normal,
        "contact_point": contact_point,
    }


def penetration_against_plane(a, plane):
    """
    Penetration of a's reference point -- inflated by a["radius"] (0 for a
    point, r for a sphere) -- against a plane given by its point and normal.

    Contact point: midway between a's lowest surface point and the plane,
    along the normal, i.e. center - (radius - depth/2) * normal.
    """
    normal = plane["normal"]
    gap = _dot(a["pos"] - plane["pos"], normal)       # signed distance plane -> a's center
    depth = a["radius"] - gap                         # positive once a's surface crosses the plane
    contact_point = a["pos"] - (a["radius"] - depth / 2)[:, None] * normal
    return penetration_decompose(a, plane, normal, depth, contact_point)


def penetration_against_sphere(a, b):
    """
    Penetration of two spheres (a point being the radius-0 case). The normal
    is the line of centers, pointing from b toward a. Contact point: on that
    line, midway between the two surfaces.
    """
    relative_pos = a["pos"] - b["pos"]
    center_distance = jnp.sqrt(_dot(relative_pos, relative_pos))
    normal = relative_pos / center_distance[:, None]
    depth = (a["radius"] + b["radius"]) - center_distance
    contact_point = a["pos"] - (a["radius"] - depth / 2)[:, None] * normal
    return penetration_decompose(a, b, normal, depth, contact_point)


class BaseGeometry(ABC):
    """
    Abstract base class for contact geometries.

    Parameters
    ----------
    name : str
        Name of the geometry (used for bookkeeping/plotting/debugging).
    parent_body : str
        Name of the body this geometry is rigidly attached to, or
        "ground_frame".
    pos : array of float, optional
        Offset of the geometry's reference point from the parent body's
        origin, expressed in the parent body's frame. Defaults to [0, 0, 0].
    orientation : array of float, optional
        Orientation of the geometry relative to the parent body's frame
        (XYZ Euler angles, consistent with the rest of biosym). Mainly
        relevant for geometries with a meaningful normal/axis, such as
        ContactHalfSpace. Defaults to [0, 0, 0].

    Attributes (set by build_kinematics)
    ------------------------------------
    body_index : int
        Index of the parent body in BodyKinematics output order (the
        model.rigid_bodies / run["FK"] order), or -1 for the ground.
    local_pos : (3,) ndarray
        Reference point in the parent body's frame (= pos).
    local_normal : (3,) ndarray
        Normal in the parent body's frame (zeros unless the geometry is a
        plane).
    """

    def __init__(self, name, parent_body, pos=None, orientation=None, **kwargs):
        self.name = name
        self.parent_body = parent_body
        self.pos = list(pos) if pos is not None else [0.0, 0.0, 0.0]
        self.orientation = list(orientation) if orientation is not None else [0.0, 0.0, 0.0]
        self.body_index = None
        self.local_pos = np.asarray(self.pos, dtype=float)
        self.local_normal = np.zeros(3)
        self._owner = None

    # ------------------------------------------------------------------
    def build_kinematics(self, model, body_kinematics):
        """
        Record where this geometry sits. Called once per geometry by the
        owning BaseContact. Subclasses with a normal (planes) extend this.

        Parameters
        ----------
        model : biosym.model.model.BiosymModel
        body_kinematics : biosym.model.contact.body_kinematics.BodyKinematics
        """
        if self.parent_body == "ground_frame":
            self.body_index = -1
        else:
            self.body_index = body_kinematics.index(self.parent_body)
        self.local_pos = np.asarray(self.pos, dtype=float)

    @abstractmethod
    def get_parameters(self):
        """
        Get this geometry's shape-specific parameters.

        Returns
        -------
        dict
            Shape parameters, e.g. {'radius': 0.05} for a sphere,
            {} for a point or half-space.
        """

    def get_radius(self):
        """Radius used by the penetration rules (0 for points and planes)."""
        return float(self.get_parameters().get("radius", 0.0))

    def get_position(self, states, constants):
        """Reference point position in the ground frame, (3,)."""
        if self._owner is None:
            raise RuntimeError(
                f"Geometry '{self.name}' kinematics have not been built yet "
                "(the owning contact model's process_eom must run first).")
        pos, _ = self._owner.geometry_positions_velocities(states, constants)
        return pos[self._owner.geometries.index(self)]

    def get_velocity(self, states, constants):
        """Reference point velocity in the ground frame, (3,)."""
        if self._owner is None:
            raise RuntimeError(
                f"Geometry '{self.name}' kinematics have not been built yet "
                "(the owning contact model's process_eom must run first).")
        _, vel = self._owner.geometry_positions_velocities(states, constants)
        return vel[self._owner.geometries.index(self)]

    def get_n_constants(self):
        """
        Get the number of additional optimization constants this geometry
        contributes (e.g. an optimizable radius). Defaults to 0; override
        in subclasses that expose shape parameters as constants.
        """
        return 0

    def get_constants(self):
        """
        Get the names of additional optimization constants this geometry
        contributes. Defaults to an empty list.
        """
        return []

    def plot(self, ax, position, mode, **kwargs):
        """
        Draw this geometry's shape at a given position (e.g. a circle for a
        sphere, a plane patch for a half-space). Default is a no-op; the
        owning BaseContact is free to handle plotting itself if a simple
        marker is enough.
        """
        pass

    def __repr__(self):
        return f"<{type(self).__name__} '{self.name}' on body '{self.parent_body}'>"