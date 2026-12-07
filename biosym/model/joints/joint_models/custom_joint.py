
from ..base_joint import BaseJoint


IDENTITY_TOL = 1e-9


def _is_identity(poly, sign=1.0):
    """Is this polynomial exactly `sign * q`? (ascending coefficients)"""
    if len(poly) != 2:
        return False
    return abs(poly[0]) <= IDENTITY_TOL and abs(poly[1] - sign) <= IDENTITY_TOL


def _build_flat_joints(joint, transform_axes):
    """Flatten an OpenSim SpatialTransform into biosym's elementary hinge/slide joints.

    Every transform axis with a driving coordinate becomes one elementary joint --
    a hinge (rotation axes 0-2) or a slide (translation axes 3-5). Axes with no
    coordinate (fixed/"Constant" function) contribute nothing and are skipped.

    A coordinate typically drives several axes at once. The *first* axis it drives
    owns the degree of freedom and uses the coordinate directly; every later axis
    is emitted as a driven joint, moving as a function of that same coordinate.
    This is what makes the patella land in the right place: Rajagopal2016's `patellofemoral_r` drives a rotation *and* two
    translations from `knee_angle_r_beta`, and keeping only the rotation left the
    body 5.4 cm out even at the zero pose.

    The map itself is a polynomial in that coordinate, fitted by the parser (see
    `OsimParser._fit_transform_axis_polynomials`). A `LinearFunction` stays exactly
    linear; a `SimmSpline` becomes a degree-5-ish fit anchored at the model's
    default pose -- exact there, tens of microns across the joint's whole range.

    A DOF-owning axis whose function is not the identity would mean the joint
    moves by `f(q)` while biosym's generalized coordinate is `q`. That cannot be
    represented without a scaled DOF, so it raises rather than quietly
    approximating the joint's own DOF. (A sign flip is the one exception -- see
    below.)
    """
    coords_by_name = {c.get("name"): c for c in joint.get("coordinates", [])}
    flat_joints = []
    seen_coords = set()

    for axis_index, axis_entry in enumerate(transform_axes):
        coord_name = axis_entry.get("coord")
        if coord_name is None:
            continue

        coord = coords_by_name.get(coord_name, {})
        # Set by OsimParser._fit_transform_axis_polynomials: the axis value as a
        # polynomial in an independent coordinate, already composed through any
        # coupler constraint on `coord_name`.
        driver = axis_entry.get("driver", coord_name)
        poly = list(axis_entry.get("poly", [0.0, 1.0]))

        axis_vector = list(axis_entry["axis"])
        owns_dof = coord_name not in seen_coords and not coord.get("driven_by")
        if owns_dof:
            # The DOF-owning axis must move by exactly q, so its polynomial has to
            # be the identity -- with one exception that real models rely on: a sign
            # flip. Rotating by `-q` about `n` is rotating by `q` about `-n`, so -1
            # folds into the axis vector exactly, and survives the renormalisation
            # ABA applies (|-n| = 1). Rajagopal2016 needs this: hip_l's adduction and
            # rotation axes are LinearFunction(-1, 0), the mirroring that makes a
            # positive `hip_adduction_l` adduct the *left* leg. Getting it wrong is
            # invisible at the zero pose and reverses the whole left hip elsewhere.
            if _is_identity(poly, -1.0):
                axis_vector = [-component for component in axis_vector]
            elif not _is_identity(poly, 1.0):
                raise NotImplementedError(
                    f"CustomJoint '{joint.get('name')}': axis {axis_index} is the "
                    f"degree of freedom for '{coord_name}' but relates to it through "
                    f"a {axis_entry.get('function')} with coefficients {poly}. Only "
                    "+-q can be represented without a scaled generalized coordinate."
                )
            driven_by = coord.get("driven_by")
            name = coord_name
        else:
            # A secondary axis is a body motion, not a decision variable: it is
            # fully determined by the coordinate that owns the DOF. A coordinate
            # that is driven or locked owns no axis, so its *first* axis keeps the
            # plain coordinate name and only genuine extras are suffixed.
            driven_by = {"coordinate": driver, "poly": poly,
                         # Retained so callers that only handle the linear case
                         # still see the right answer when the fit *is* linear.
                         "scale": poly[1] if len(poly) > 1 else 0.0,
                         "offset": poly[0] if poly else 0.0}
            name = (coord_name if coord_name not in seen_coords
                    else f"{coord_name}_axis{axis_index}")

        seen_coords.add(coord_name)
        flat_joints.append({
            "name": name,
            "type": "hinge" if axis_entry["role"] == "rotation" else "slide",
            "axis": axis_vector,
            "range": coord.get("range", [-3.14, 3.14]),
            "parent": joint.get("parent"),
            "child": joint.get("child"),
            "damping": coord.get("damping", 0.0) if owns_dof else 0.0,
            "stiffness": coord.get("stiffness", 0.0) if owns_dof else 0.0,
            "armature": coord.get("armature", 0.0) if owns_dof else 0.0,
            # Set when this joint is not a degree of freedom: either a
            # CoordinateCouplerConstraint drives its coordinate from another one,
            # or it is a secondary axis of a coordinate handled above. Either way
            # the joint still moves.
            "driven_by": driven_by,
        })

    return flat_joints


class CustomJoint(BaseJoint):
    """
    CustomJoint OpenSim joint model implementation.

    Parameters
    ----------
    joint :
        Parsed joint data from the OpenSim model, including a
        "transform_axes" entry (see `opensim_utils.spatial_transform_axes`)
        describing the joint's SpatialTransform.

    Notes
    -----
    OpenSim's CustomJoint allows an arbitrary combination of up to 6
    (3 rotational + 3 translational) elementary transforms, each driven by
    a coordinate through an arbitrary function. This translator decomposes
    it into a sequence of axis-aligned hinge/slide joints (the same
    elementary types PlanarJoint already produces), one per *axis*, in the
    order the SpatialTransform defines them. Axes beyond the first for a
    given coordinate keep moving as polynomial functions of it rather than
    being dropped -- see `_build_flat_joints` for how nonlinear
    (SimmSpline) coupling is handled and what it costs.
    """

    def __init__(self, joint):
        self.joint_type = joint.get("type")
        if self.joint_type != "CustomJoint":
            raise ValueError(f"Expected a CustomJoint, but got '{self.joint_type}'.")

        transform_axes = joint.get("transform_axes")
        if not transform_axes:
            raise ValueError(f"CustomJoint '{joint.get('name')}' is missing 'transform_axes' data.")

        self.flat_joints = _build_flat_joints(joint, transform_axes)
        if not self.flat_joints:
            raise ValueError(f"CustomJoint '{joint.get('name')}' produced no DOFs.")

    def get_names(self):
        return [j["name"] for j in self.flat_joints]

    def get_type(self):
        return [j["type"] for j in self.flat_joints]

    def get_axis(self):
        return [j["axis"] for j in self.flat_joints]

    def get_range(self):
        return [j["range"] for j in self.flat_joints]

    def get_parent_body(self):
        return [j["parent"] for j in self.flat_joints]

    def get_child_body(self):
        return [j["child"] for j in self.flat_joints]

    def get_damping(self):
        return [j["damping"] for j in self.flat_joints]

    def get_stiffness(self):
        return [j["stiffness"] for j in self.flat_joints]
