import xml.etree.ElementTree as ET

import numpy as np

from biosym.model.parsers.base_parser import BaseParser
from biosym.utils import useful_functions as uf


def _floats(text, default):
    """Floats of a space separated MJCF attribute, or ``default`` when it is absent."""
    return [float(x) for x in (text if text is not None else default).split()]


def quat_to_matrix(quat):
    """
    Build the rotation matrix of a MuJoCo quaternion.

    Parameters
    ----------
    quat : array-like of float
        ``[w, x, y, z]``; normalised here, as MuJoCo's compiler does.

    Returns
    -------
        3x3 rotation matrix that maps vectors in the rotated (child) frame to the parent frame.
    """
    w, x, y, z = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def inertia_from_element(inertial):
    """
    Read the inertia tensor of an MJCF ``<inertial>`` element in the body frame.

    Parameters
    ----------
    inertial : xml.etree.ElementTree.Element
        ``<inertial>`` with either ``fullinertia`` (``Ixx Iyy Izz Ixy Ixz Iyz``) or ``diaginertia`` and an optional
        ``quat`` (the principal axes, MuJoCo's own form).

    Returns
    -------
        ``[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`` about the centre of mass, in the body frame.
    """
    if inertial.get("fullinertia") is not None:
        return _floats(inertial.get("fullinertia"), "0 0 0 0 0 0")
    diag = _floats(inertial.get("diaginertia"), "0 0 0")
    R = quat_to_matrix(_floats(inertial.get("quat"), "1 0 0 0"))
    full = R @ np.diag(diag) @ R.T
    return [full[0, 0], full[1, 1], full[2, 2], full[0, 1], full[0, 2], full[1, 2]]


class MujocoParser(BaseParser):
    """
    Parser for Mujoco model files.

    Reads the body tree (``pos``, ``quat`` except on root bodies, ``<inertial>``), the hinge and slide joints,
    ``<site>`` elements, and
    ``<equality><joint joint1= joint2= polycoef=>`` couplings, which become joints driven by a polynomial of another
    joint (``driven_by``). ``<include>`` and default classes are not resolved: a model that uses them should be
    flattened first, for example by compiling it with the ``mujoco`` package and writing the explicit values.
    """

    def __init__(self, model_file, verbose=False) -> None:
        super().__init__(model_file)
        self.xml_tree = ET.parse(model_file)
        self.root = self.xml_tree.getroot()
        self.data = {
            "bodies": [],
            "joints": [],
            "sites": [],  # Sites are plotting elements in mujoco
        }
        self._parse(verbose)

    def _parse(self, verbose=False) -> None:
        def parse_body(body_element, parent_name=None) -> None:
            # Parsing basic properties of body
            body_name = body_element.get("name")
            if verbose:
                print(f"Parsing body: {body_name}, Parent: {parent_name}")

            # Extract body_offset from XML's "pos" attribute
            pos = body_element.get("pos", "0 0 0")  # Default to [0, 0, 0] if not provided
            body_offset = [float(x) for x in pos.split()]  # Convert to list of floats
            # Orientation of the body frame in its parent (MuJoCo "quat", w x y z), as the body-fixed XYZ Euler angles
            # biosym keeps in "body_orientation" (see useful_functions.rotation_matrix_xyz). The quat of a root body
            # (a child of <worldbody>) is not applied: biosym's world is the root's frame, with "up" given by
            # <option gravity>; biosym's 2D models rotate the root only to show it upright in MuJoCo's z-up viewer.
            body_orientation = [0.0, 0.0, 0.0]
            quat = body_element.get("quat")
            if quat is not None and parent_name != "ground_frame":
                body_orientation = uf.rot_mat_to_xyz(quat_to_matrix(_floats(quat, "1 0 0 0"))).tolist()
            elif quat is not None and _floats(quat, "1 0 0 0") != [1.0, 0.0, 0.0, 0.0] and verbose:
                print(f"MujocoParser: the quat of the root body '{body_name}' is not applied.")

            # Extract mass, inertia, and com the same way
            inertia_element = body_element.find("inertial")
            if inertia_element is None:
                inertia_element = ET.Element("inertial")
            body_mass = [float(inertia_element.get("mass", "0"))]
            body_inertia = inertia_from_element(inertia_element)
            body_com = [float(x) for x in inertia_element.get("pos", "0 0 0").split()]

            # Parsing joint information in the current body
            body_joints = []
            for joint in body_element.findall("joint"):
                joint_name = joint.get("name")
                if not joint_name:
                    continue
                # print(f"Joint found in {body_name}: {joint_name}")
                joint_type = joint.get("type", "hinge")   # MuJoCo's default joint type
                joint_axis_values = [float(x) for x in joint.get("axis", "0 0 1").split()]
                if verbose:
                    print(f"Joint axis values: {joint_axis_values}")
                if joint_type == "hinge" and any(abs(v) > 1e-9 for v in _floats(joint.get("pos"), "0 0 0")):
                    print(f"MujocoParser: hinge '{joint_name}' has pos={joint.get('pos')}; biosym rotates about the body "
                          "origin, so move the body frame to the joint anchor.")
                joint_range_values = [float(x) for x in joint.get("range", "0 0").split()]
                joint_damping = float(joint.get("damping", default_joint.get("damping", "0.0")))
                joint_stiffness = float(joint.get("stiffness", default_joint.get("stiffness", "0.0")))
                joint_armature = float(joint.get("armature", default_joint.get("armature", "0.0")))

                body_joints.append(
                    {
                        "name": joint_name,
                        "type": joint_type,
                        "axis": joint_axis_values,
                        "range": joint_range_values,
                        "parent": parent_name,
                        "child": body_name,
                        "damping": joint_damping,
                        "stiffness": joint_stiffness,
                        "armature": joint_armature,
                    }
                )
                if joint_name in couplings:
                    body_joints[-1]["driven_by"] = couplings[joint_name]

            for site in body_element.findall("site"):
                site_name = site.get("name")
                if not site_name:
                    continue
                # print(f"Site found in {body_name}: {site_name}")
                site_pos = [float(x) for x in site.get("pos", "0 0 0").split()]
                self.data["sites"].append(
                    {
                        "name": site_name,
                        "pos": site_pos,
                        "parent": body_name,
                    }
                )

            self.data["joints"] += body_joints  # Add joints to the main list
            # Store the parsed body and its joints
            self.data["bodies"].append(
                {
                    "name": body_name,
                    "parent": parent_name,
                    "body_offset": body_offset,
                    "body_orientation": body_orientation,
                    "mass": body_mass,
                    "inertia": body_inertia,
                    "com": body_com,
                    "joints": body_joints,  # Joints under the current body
                }
            )

            # Recursively parse the sub-body
            for child_body in body_element.findall("body"):
                parse_body(child_body, parent_name=body_name)

        # Start parsing from the root worldbody
        self.defaults = self.root.find(".//default")
        default_joint = self.defaults.find(".//joint") if self.defaults is not None else None
        if default_joint is None:
            default_joint = ET.Element("joint")
        couplings = self._joint_couplings()
        for body in self.root.findall(".//worldbody/body"):
            parse_body(body, parent_name="ground_frame")
        unknown = set(couplings) - {j["name"] for j in self.data["joints"]}
        if unknown:
            raise ValueError(f"MujocoParser: <equality><joint> couples joints that no body defines: {sorted(unknown)}")

        # Mujoco often does not have an explicit ground contact model stated, so we set all joints to possibly be in contact
        # The contact model should come from a yaml file.
        # Mujoco GC models are currently not supported - but the definition in the mujoco file is possible
        self.external_forces_bodies = []
        self.contact_elements = self.root.findall(".//contact")
        if self.contact_elements != []:
            assert len(self.contact_elements) == 1, "Only one contact element is allowed in the mujoco model file"
            self.contact_elements = self.contact_elements[0]
        else:
            self.contact_elements = None

        # Get the default gravity vector - if <option gravity> is not set, it defaults to [0, -9.81, 0]
        option = self.root.find(".//option")
        gravity = option.get("gravity", "0 -9.81 0") if option is not None else "0 -9.81 0"
        self.gravity = [float(x) for x in gravity.split()]

        # We currently only allow externally specified actuators
        # to be in the mujoco model file, so we set the actuator list to None
        self.actuator_elements = self.root.findall(".//actuator")
        if self.actuator_elements != []:
            assert len(self.actuator_elements) == 1, "Only one actuator element is allowed in the mujoco model file"
            self.actuator_elements = self.actuator_elements[0]
        else:
            self.actuator_elements = None

        if verbose:
            # Print all parsed 'body_offset'
            print("\nParsed Body Offsets:")
            for body in self.data["bodies"]:
                body_offset = body.get("body_offset")
                print(f"  Body: {body['name']}, Offset: {body_offset}")

    def _joint_couplings(self):
        """
        Read the joint couplings of ``<equality><joint>``.

        MuJoCo's joint equality holds ``q1 - q1_0 = sum_k c_k (q2 - q2_0)^k`` (``polycoef``, five coefficients, the
        reference positions taken as zero here). ``joint1`` then moves with ``joint2`` and is no degree of freedom. A
        coupling without ``joint2`` locks ``joint1`` at ``c_0``.

        Returns
        -------
            Joint name to its ``driven_by`` entry ``{"coordinate", "poly", "scale", "offset"}``.
        """
        couplings = {}
        for eq in self.root.findall(".//equality/joint"):
            if str(eq.get("active", "true")).lower() == "false":
                continue
            poly = _floats(eq.get("polycoef"), "0 1 0 0 0")
            driver = eq.get("joint2")
            couplings[eq.get("joint1")] = {"coordinate": driver, "poly": poly, "scale": poly[1] if driver else 0.0,
                                           "offset": poly[0]}
        chained = [n for n, c in couplings.items() if c["coordinate"] in couplings]
        if chained:
            raise ValueError(f"MujocoParser: joints {chained} are coupled to joints that are coupled themselves; "
                             "compose the polynomials so every coupling names an independent joint.")
        return couplings

    def get_n_bodies(self):
        """Returns the number of bodies in the model."""
        return len(self.data["bodies"])

    def get_n_joints(self):
        """Returns the number of joints in the model."""
        return len(self.data["joints"])

    def get_bodies(self):
        """Returns the list of bodies in the model."""
        return self.data["bodies"]

    def get_joints(self):
        """Returns the list of joints in the model."""
        return self.data["joints"]

    def get_n_sites(self):
        """Returns the number of sites in the model."""
        return len(self.data["sites"])

    def get_sites(self):
        """Returns the list of sites in the model."""
        return self.data["sites"]

    def get_n_external_forces(self):
        """
        Returns the number of bodies, where external forces can be applied.
        In mujoco, ground contact isn't explicitly stated, so that should be in a config somewhere.
        """
        return len(self.external_forces_bodies) * 3

    def get_external_forces_bodies(self):
        """Returns the list of bodies, where external forces can be applied."""
        return self.external_forces_bodies

    def get_n_internal_forces(self):
        """Returns the number of internal forces in the model."""
        return len(self.actuators) if self.actuators is not None else 0

    def get_internal_forces(self):
        """Returns the list of internal forces in the model."""
        return self.actuators

    def get_gravity(self):
        """Returns the gravity vector in the model."""
        return self.gravity

    def get_bodies(self):
        """Returns the list of bodies in the model."""
        return self.data["bodies"]

    def get_joints(self):
        """Returns the list of joints in the model."""
        return self.data["joints"]

    def has_actuators(self):
        """Returns True if the model has actuators, False otherwise."""
        return self.actuator_elements is not None

    def get_actuators(self):
        """Returns the xml entries for the actuators in the model."""
        return self.actuator_elements

    def has_contact_model(self):
        """Returns True if the model has a contact model, False otherwise."""
        return self.contact_elements is not None

    def get_contact_model(self):
        """Returns the xml entries for the contact model in the model."""
        return self.contact_elements
