
import numpy as np

from biosym.model.contact.base_geometry import BaseGeometry
from biosym.utils import useful_functions as uf


class ContactHalfSpace(BaseGeometry):
    """
    An infinite flat half-space (plane), rigidly attached to a body, used as
    the ground/terrain side of a contact pair. Maps directly onto OpenSim's
    ContactHalfSpace geometry, e.g.:

        {'name': 'ground_contact', 'type': 'ContactHalfSpace',
         'parent_body': 'ground_frame', 'location': [0.0, 0.0, 0.0],
         'orientation': [0.0, 0.0, -1.57], 'parameters': {}}

    Parameters
    ----------
    name : str
        Name of the half-space (e.g. "ground_contact" in OpenSim).
    parent_body : str
        Name of the body this half-space is rigidly attached to. Usually the
        ground, but a half-space on a moving body (treadmill belt, tilting
        platform) is handled the same way: its point and normal are carried
        by the body's pose.
    pos : array of float, optional
        A point on the plane, as an offset from the parent body's origin, in
        the body's frame. Defaults to [0, 0, 0]. OpenSim's "location".
    orientation : array of float, optional
        XYZ Euler angles (uf.rotation_matrix_xyz, the same utility
        osim_parser.py uses) rotating the half-space relative to the parent
        body's frame. Defaults to [0, 0, 0]. OpenSim's "orientation".

    Notes
    -----
    OpenSim's convention is that a ContactHalfSpace's solid region is local
    +X (points with x > 0 are inside), so the OUTWARD contact normal is local
    -X, rotated by "orientation" into the parent body's frame. If forces point
    the wrong way for some model, check local_normal first.

    A half-space owns no penetration rules: it is always the "surface" side
    of a pair (the `other` argument), never the feature.
    """

    def __init__(self, name, parent_body, pos=None, orientation=None, **kwargs):
        super().__init__(name, parent_body, pos=pos, orientation=orientation, **kwargs)

    def build_kinematics(self, model, body_kinematics):
        super().build_kinematics(model, body_kinematics)
        self.local_normal = np.asarray(
            uf.rotation_matrix_xyz(self.orientation) @ np.array([-1.0, 0.0, 0.0]), dtype=float)

    def get_parameters(self):
        """A half-space is infinite and has no shape parameters beyond its
        placement, which already lives on the base class (pos/orientation)."""
        return {}

    def get_normal(self, states, constants):
        """Outward unit normal in the ground frame for the current state, (3,)."""
        if self._owner is None:
            raise RuntimeError(
                f"Geometry '{self.name}' kinematics have not been built yet "
                "(the owning contact model's process_eom must run first).")
        return self._owner.geometry_normals(states, constants)[self._owner.geometries.index(self)]
