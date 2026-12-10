"""Coordinate conversions shared by biomechanical plot layers."""

import numpy as np

from biosym.utils.useful_functions import rotation_matrix_xyz


def slope_to_global(values: np.ndarray | None, slope_deg: float | None) -> np.ndarray | None:
    """Rotate slope-frame points or vectors into the global display frame.

    Parameters
    ----------
    values : array-like or None
        Positions or vectors whose final dimension contains X, Y, and Z.
    slope_deg : float or None
        Counterclockwise rotation about global Z, in degrees. Zero or None
        leaves the input unchanged.

    Returns
    -------
    numpy.ndarray or None
        Rotated coordinates, or the unchanged input for a zero slope.
    """
    if values is None or slope_deg is None or float(slope_deg) == 0.0:
        return values
    rotation = rotation_matrix_xyz([0.0, 0.0, float(slope_deg)], force_2d=True, degrees=True)
    return np.asarray(values) @ rotation.T
