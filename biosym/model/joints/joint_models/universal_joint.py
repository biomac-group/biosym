
from ..base_joint import BaseJoint
from .custom_joint import _build_flat_joints


class UniversalJoint(BaseJoint):
    """
    UniversalJoint OpenSim joint model implementation.

    Parameters
    ----------
    joint :
        Parsed joint data from the OpenSim model, including a
        "transform_axes" entry (see `opensim_utils.spatial_transform_axes`):
        two independent rotational coordinates, about the joint frame's X
        axis then its (rotated) Y axis.

    Notes
    -----
    A UniversalJoint is a fixed-axis special case of CustomJoint (2
    rotational DOFs, no coupling functions), so it reuses the same
    axis-to-hinge flattening logic.
    """

    def __init__(self, joint):
        self.joint_type = joint.get("type")
        if self.joint_type != "UniversalJoint":
            raise ValueError(f"Expected a UniversalJoint, but got '{self.joint_type}'.")

        transform_axes = joint.get("transform_axes")
        if not transform_axes:
            raise ValueError(f"UniversalJoint '{joint.get('name')}' is missing 'transform_axes' data.")

        self.flat_joints = _build_flat_joints(joint, transform_axes)
        if len(self.flat_joints) != 2:
            raise ValueError(
                f"UniversalJoint '{joint.get('name')}' must produce exactly 2 DOFs. "
                f"Found {len(self.flat_joints)}."
            )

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
