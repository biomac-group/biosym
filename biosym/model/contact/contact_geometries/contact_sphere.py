
from biosym.model.contact.base_geometry import (
    BaseGeometry,
    penetration_against_plane,
    penetration_against_sphere,
    register_penetration,
)


class ContactSphere(BaseGeometry):
    """
    A sphere of fixed radius, rigidly attached to a body, used as a
    contact-capable geometry. Maps directly onto OpenSim's ContactSphere
    geometry, parsed with OsimParser with the structure e.g.:

        {'name': 'foretoe_r', 'type': 'ContactSphere', 'parent_body': 'foretoe_r',
         'location': [0.028, -0.049, 0.002], 'orientation': [0.0, -1.57, -3.14],
         'parameters': {'radius': '0.05'}}

    Parameters
    ----------
    name : str
        Name of the sphere.
    parent_body : str
        Name of the body this sphere is rigidly attached to.
    pos : array of float, optional
        Offset of the sphere's center from the parent body's origin, in the
        body's frame. Defaults to [0, 0, 0]. Corresponds to OpenSim's
        "location".
    radius : float
        Radius of the sphere. When constructed from osim_parser output,
        parameters["radius"] arrives as a string and must be cast to float
        by the caller (contact_parser.py) before being passed here.

    Notes
    -----
    A sphere's reference point is its center, so its kinematics are those of
    a ContactPoint; the radius only enters the penetration calculation.

    "orientation" from the OpenSim data is intentionally unused: a sphere
    looks the same from every angle.

    The radius is currently a fixed float, not an optimization constant.
    """

    def __init__(self, name, parent_body, pos=None, radius=0.0, **kwargs):
        super().__init__(name, parent_body, pos=pos, **kwargs)
        self.radius = float(radius)

    def get_parameters(self):
        return {"radius": self.radius}


# ----------------------------------------------------------------------
# Penetration rules owned by ContactSphere, registered at import time.
# ----------------------------------------------------------------------
@register_penetration("ContactSphere", "ContactHalfSpace")
def _sphere_vs_plane(sphere, plane):
    return penetration_against_plane(sphere, plane)


@register_penetration("ContactSphere", "ContactSphere")
def _sphere_vs_sphere(a, b):
    return penetration_against_sphere(a, b)
