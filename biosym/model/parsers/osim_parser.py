import xml.etree.ElementTree as ET
import contextlib
import os
import sys
import tempfile
import numpy as np
import opensim as osim

from biosym.model.parsers.base_parser import BaseParser
from biosym.utils import opensim_utils as osu
from biosym.utils import useful_functions as uf

@contextlib.contextmanager
def _suppress_native_output():
    """Suppress stdout/stderr emitted by native libraries during model loading."""
    sys.stdout.flush()
    sys.stderr.flush()
    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stdout_fd)
        os.close(stderr_fd)


def _monomial_exponents(k: int, degree: int, cross_degree: int = None) -> np.ndarray:
    """Exponent rows for the muscle-path monomial basis in `k` variables.

    With `cross_degree` left as None this is every monomial of total degree
    <= `degree`, which costs C(k+d, k) terms -- 84 at k = 3, d = 6, and 210 at
    k = 4. Every term is evaluated at every node of every NLP iteration, so that
    is worth avoiding if a smaller basis fits as well.

    A smaller one does, because the two effects being modelled are not the same
    size. A muscle's length along any *one* coordinate needs real polynomial
    degree -- the separable fit it replaces used degree 5, and dropping to 3 cost
    an order of magnitude in accuracy. The *coupling* between coordinates is a
    second-order wrapping effect and needs far less. So when `cross_degree` is
    given, a monomial is kept if either

      * it involves a single variable and its degree is <= `degree`, or
      * its total degree is <= `cross_degree`.

    At k = 3, degree 6, cross_degree 3 that is 29 terms rather than 84, and it
    measures as accurate as the full basis (see
    `scratch/sweep_path_fit_config.py`).

    Returns (n_terms, k) int array, including the all-zero constant row.
    """
    rows = [()]
    limit = degree if cross_degree is None else max(degree, cross_degree)
    for _ in range(k):
        rows = [r + (e,) for r in rows for e in range(limit + 1)
                if sum(r) + e <= limit]
    if cross_degree is not None:
        rows = [r for r in rows
                if sum(1 for e in r if e) <= 1 or sum(r) <= cross_degree]
    return np.array(sorted(rows, key=lambda r: (sum(r), r)), dtype=int).reshape(-1, k)


def _stepwise_select(A, b, max_terms=40, rel_error=0.05, min_error_change=0.01):
    """
    Forward stepwise regression as in the BioMAC-Sim-Toolbox (``Gait3d/computeMomentArms.m``).

    Columns of ``A`` are added one at a time, each time the one that lowers the RMS residual of the least-squares fit
    the most, until the RMS residual is at most ``rel_error`` of the largest ``|b|``, the last column improved the RMS
    by less than the fraction ``min_error_change``, or ``max_terms`` columns have been selected.

    Parameters
    ----------
    A : numpy.ndarray
        Candidate columns, shape ``(n_rows, n_candidates)``.
    b : numpy.ndarray
        Observations, shape ``(n_rows,)``.
    max_terms : int, optional
        Maximum number of selected columns. Default 40.
    rel_error : float, optional
        Stop when the RMS residual is below this fraction of ``max(|b|)``. Default 0.05.
    min_error_change : float, optional
        Stop when a new column lowers the RMS residual by less than this fraction. Default 0.01.

    Returns
    -------
    tuple
        Selected column indices in the order they were added, and their least-squares coefficients.
    """
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    n_rows, n_cand = A.shape
    max_obs = np.max(np.abs(b)) if b.size else 0.0
    selected, rms, coeffs = [], None, np.zeros(0)
    for i in range(1, n_cand + 1):
        rest = [j for j in range(n_cand) if j not in selected]
        trial = np.array([np.linalg.norm(A[:, selected + [j]] @ np.linalg.lstsq(A[:, selected + [j]], b, rcond=None)[0] - b)
                          for j in rest]) / np.sqrt(n_rows)
        best = int(np.argmin(trial))
        if i > 1 and (rms - trial[best]) / rms < min_error_change:
            break
        if i > max_terms:
            break
        selected.append(rest[best])
        coeffs = np.linalg.lstsq(A[:, selected], b, rcond=None)[0]
        rms = np.sqrt(np.sum((A[:, selected] @ coeffs - b) ** 2) / n_rows)
        if rms <= rel_error * max_obs:
            break
    return selected, coeffs


def _strip_leading_junk(raw_bytes):
    """Strip any bytes preceding the XML declaration/root element.

    Some .osim files (e.g. exported via certain editors) carry a stray
    leading byte sequence (such as a U+2028 LINE SEPARATOR) before the
    "<?xml" declaration. Both the OpenSim C++ XML parser and Python's
    ElementTree reject this, so strip anything before the first "<".
    """
    idx = raw_bytes.find(b"<")
    if idx > 0:
        return raw_bytes[idx:]
    return raw_bytes

class OsimParser(BaseParser):
    """
    General Parser for OpenSim model files (.osim).
    This class leverages the OpenSim API for exact kinematic and inertial transforms,
    and the XML ElementTree for extracting Custom Forces and Contact Geometries.
    
    """

    # How a SimmSpline TransformAxis becomes a polynomial: "toolbox" (default; BioMAC-Sim-Toolbox: degree-4 least-squares
    # polyfit through the knots) or "anchored" (opensim_utils.fit_polynomial, up to degree 7 over the driver's range).
    # Class-level so that BiosymModel can set it from the model yaml before parsing.
    transform_fit = "toolbox"

    @classmethod
    def configure_from_cfg(cls, cfg):
        """
        Apply `additional_parameters.transform_fit` of a model yaml before the file is parsed.

        Parameters
        ----------
        cfg : dict or None
            Parsed model yaml, or None for models without one. An absent entry resets to "toolbox".
        """
        params = ((cfg or {}).get("model", {}).get("additional_parameters", {}) or {})
        cls.transform_fit = params.get("transform_fit") or "toolbox"

    def __init__(self, model_file, verbose=False, fit_muscle_paths=None, muscle_paths=None):
        """
        Parse an OpenSim model file.

        Parameters
        ----------
        model_file : str
            Path of the ``.osim`` file.
        verbose : bool, optional
            Print a summary of the parsed model.
        fit_muscle_paths : bool or None, optional
            ``None`` (default): fit the path of every muscle whose muscle model requires one and that has none yet,
            neither in ``muscle_paths`` nor in the on-disk cache of earlier fits (`muscle_path_fit_needed`); new fits
            are cached. ``True`` refits every muscle that requires a path. ``False`` fits nothing and uses no cache, so
            the muscles that need a path and have none are skipped by the actuator parser. Muscles whose model brings
            its own path data (``Gait3dMuscle``) are never fitted here.
        muscle_paths : dict or None, optional
            Fits the model already contains, ``{muscle_name: fit}``, as `_fit_muscle_paths` returns them.
        """
        super().__init__(model_file)
        self.fit_muscle_paths = fit_muscle_paths
        self.muscle_paths = dict(muscle_paths or {})

        with open(model_file, "rb") as file:
            raw_bytes = file.read()
        clean_bytes = _strip_leading_junk(raw_bytes)

        # If the file had stray bytes before the XML declaration, the
        # OpenSim C++ parser (which reads from a path, not a string) needs
        # a cleaned copy on disk to load from.
        model_file_for_api = model_file
        tmp_path = None
        if clean_bytes != raw_bytes:
            tmp_fd, tmp_path = tempfile.mkstemp(suffix=".osim")
            with os.fdopen(tmp_fd, "wb") as tmp_file:
                tmp_file.write(clean_bytes)
            model_file_for_api = tmp_path

        try:
            # Load the model via the API to access exact spatial kinematics
            with _suppress_native_output():
                self.model = osim.Model(model_file_for_api)
                self.state = self.model.initSystem()
        finally:
            if tmp_path is not None:
                os.remove(tmp_path)

        # --- XML CLEANING STEP ---
        # OpenSim sometimes writes illegal C++ namespaces (::) into XML tags.
        # We clean the colons from the (already stray-byte-stripped) text,
        # and then parse the tree.
        clean_xml_text = clean_bytes.decode("utf-8").replace("::", "_")
        self.root = ET.fromstring(clean_xml_text)
        # -----------------------------

        self.data = {
            "bodies": [],
            "joints": [],
            "sites": [], 
            "contact_geometries": [], 
            "forces": []
        }
        
        self._parse(verbose)

    def _parse(self, verbose=False):
        model = self.model
        
        # 1. Parse Gravity
        try:
            gravity_vec = osu.call_first(model, ("getGravity", "get_gravity"))
            self.gravity = osu.vec3_to_list(gravity_vec) if gravity_vec else [0.0, -9.81, 0.0]
        except Exception:
            self.gravity = [0.0, -9.81, 0.0]

        # ---------------------------------------------------------
        # PASS 1: Parse Bodies (using OpenSim API)
        # ---------------------------------------------------------
        body_set = osu.call_first(model, ("getBodySet",)) if hasattr(model, "getBodySet") else None
        bodies_dict = {}
        
        if body_set is not None:
            for i in range(body_set.getSize()):
                body = body_set.get(i)
                body_name = body.getName()
                if not body_name:
                    continue
                
                mass = osu.call_first(body, ("getMass", "get_mass"))
                com_vec = osu.call_first(body, ("getMassCenter", "get_mass_center"))
                com = osu.vec3_to_list(com_vec)
                inertia = osu.call_first(body, ("getInertia", "get_inertia"))
                inertia_vals = osu.inertia_to_list(inertia) 

                if (mass is None) or (com is None) or (inertia_vals is None) or (len(inertia_vals) != 6):
                        continue

                body_data = {
                    "name": body_name,
                    "parent": "ground_frame", # Default, overwritten in Pass 2
                    "mass": [float(mass)],
                    "inertia": inertia_vals,
                    "com": com,
                    "joints": [],
                }
                bodies_dict[body_name] = body_data
                self.data["bodies"].append(body_data)

        # ---------------------------------------------------------
        # PASS 2: Parse Joints & Construct Hierarchy (using OpenSim API)
        # ---------------------------------------------------------
        joint_set = osu.call_first(model, ("getJointSet",)) if hasattr(model, "getJointSet") else None
        
        if joint_set is not None:
            for i in range(joint_set.getSize()):
                joint = joint_set.get(i)
                
                # Use utility to get parent/child strings and frames
                parent_frame, child_frame, parent_name, child_name = osu.joint_frames(joint)
                if not parent_name or not child_name:
                    continue

                # Extract raw spatial arrays for parent/child frames (translation and orientation)
                parent_trans, parent_orient, child_trans, child_orient = osu.joint_offsets(joint)

                # Update the child body's topological parent
                if child_name in bodies_dict:
                    bodies_dict[child_name]["parent"] = parent_name

                # Get the exact OpenSim joint type (e.g., "WeldJoint", "PinJoint", etc.)
                osim_joint_type = joint.getConcreteClassName() if joint else "UnknownJointType"
                
                # Create generic Joint container
                joint_data = {
                    "name": joint.getName(),
                    "type": osim_joint_type,
                    "parent": parent_name,
                    "child": child_name,
                    "parent_offset": np.round(parent_trans, 10).tolist(),
                    "parent_orientation": np.round(parent_orient, 10).tolist(),
                    "child_offset": np.round(child_trans, 10).tolist(),
                    "child_orientation": np.round(child_orient, 10).tolist(),
                    "coordinates": []
                }

                if osim_joint_type in ("CustomJoint", "UniversalJoint"):
                    joint_data["transform_axes"] = osu.spatial_transform_axes(
                        joint, self._coordinate_defaults(model))
                    self._fold_constant_axes(joint_data)

                # Parse coordinates (DOF) inside this joint
                coordinates = osu.coordinate_list(joint)

                for coord in coordinates:
                    # Extract physiological ranges (if exists)
                    try:
                        coord_range = [coord.getRangeMin(), coord.getRangeMax()]
                    except Exception:
                        coord_range = [-3.14, 3.14]
                    
                    # Extract dynamic properties (if exists)
                    try:
                        damping = float(osu.call_first(coord, ("getDamping", "get_damping")))
                    except Exception:
                        damping = 0.0
                    try:
                        stiffness = float(osu.call_first(coord, ("getStiffness", "get_stiffness")))
                    except Exception:
                        stiffness = 0.0
                    
                    # A locked coordinate is held at its default value by OpenSim --
                    # it is not a degree of freedom, and OpenSim ignores attempts to
                    # set it. Importing it as free would give the model motion the
                    # source does not have (Rajagopal2016 locks both subtalars, both
                    # mtps and all four wrist coordinates: eight phantom DOFs).
                    try:
                        locked = bool(osu.call_first(coord, ("getDefaultLocked", "get_locked")))
                    except Exception:
                        locked = False
                    try:
                        default_value = float(osu.call_first(
                            coord, ("getDefaultValue", "get_default_value")))
                    except Exception:
                        default_value = 0.0

                    # Append the parsed data
                    joint_data["coordinates"].append({
                        "name": coord.getName(),
                        "range": coord_range,
                        "damping": damping,
                        "stiffness": stiffness,
                        "armature": 0.0, # OpenSim doesn't have a direct armature equivalent, set to 0.0 or use a heuristic if needed
                        "locked": locked,
                        "default_value": default_value,
                    })
                
                # Save the joint to the dictionary and also link it to the child body for easy access later
                self.data["joints"].append(joint_data)
                if child_name in bodies_dict:
                    bodies_dict[child_name]["joints"].append(joint_data)

        # ---------------------------------------------------------
        # PASS 2b: Eliminate coordinates driven by a coupler constraint
        # ---------------------------------------------------------
        self._eliminate_locked_coordinates(verbose)
        self._eliminate_dependent_coordinates(verbose)
        self._fit_transform_axis_polynomials(model, verbose)

        # ---------------------------------------------------------
        # PASS 3: Parse Markers / Sites (using OpenSim API)
        # ---------------------------------------------------------
        markers = osu.iter_markers(model)
        if markers:
            for marker in markers:
                marker_name = marker.getName()

                parent_body = ""
                if hasattr(marker, "getParentFrame"):
                    parent_frame = marker.getParentFrame()
                    parent_body = osu.normalize_body_name(parent_frame.getName()) if parent_frame is not None else ""
                if not parent_body and hasattr(marker, "getBodyName"):
                    parent_body = osu.normalize_body_name(marker.getBodyName())
                
                if not parent_body:
                    continue

                marker_pos = None
                if hasattr(marker, "getLocation"):
                    marker_pos = osu.vec3_to_list(marker.getLocation())
                elif hasattr(marker, "get_location"):
                    marker_pos = osu.vec3_to_list(marker.get_location())
                
                if marker_pos is None:
                    raise ValueError(f"Marker '{marker_name}' location not found.")
                
                # Extract marker weight (how trusted the marker is) if available (default to 1.0 if not specified)
                try:
                    weight = float(osu.call_first(marker, ("getWeight", "get_weight")))
                except Exception:
                    weight = 1.0 # Default weight if not specified
                
                self.data["sites"].append({
                    "name": marker_name,
                    "pos": marker_pos,
                    "parent": parent_body,
                    "weight": weight
                    })

        # ---------------------------------------------------------
        # PASS 4: Parse Contact Geometries (using XML)
        # ---------------------------------------------------------
        # Find ContacGeometrySet in the XML tree (handles different OpenSim versions and conventions)
        contact_set = self.root.find(".//ContactGeometrySet/objects")

        if contact_set is not None:
            for contact in contact_set:
                geometry_data = {
                    "name": contact.get("name"),
                    "type": contact.tag, # e.g., "ContactSphere", "ContactHalfSpace", etc.
                    "parent_body": None,
                    "location": [0.0, 0.0, 0.0], # Default, overwritten if location is specified
                    "orientation": [0.0, 0.0, 0.0], # Default, overwritten if orientation is specified
                    "parameters": {} # Everything else goes here; e.g., radius for ContactSphere
                }

                # Scrape the XML tags
                for param in contact:
                    if param.text and param.text.strip():
                        tag = param.tag
                        text_val = param.text.strip()
                        
                        # Intercept known tags for parent body, location, and orientation; everything else goes into parameters dict
                        if tag == "socket_frame":
                            geometry_data["parent_body"] = osu.normalize_body_name(text_val)
                        elif tag == "location":
                            geometry_data["location"] = [float(x) for x in text_val.split()]
                        elif tag == "orientation":
                            geometry_data["orientation"] = [float(x) for x in text_val.split()]
                        else:
                            # Generic catch-all (radius, stiffness, friction, etc.)
                            geometry_data["parameters"][tag] = text_val

                self.data["contact_geometries"].append(geometry_data)
    
        # ---------------------------------------------------------
        # PASS 5: Parse Forces (using XML)
        # ---------------------------------------------------------
        # Find the ForceSet in the XML tree (handles different OpenSim versions and conventions)
        force_set = self.root.find(".//ForceSet/objects")

        if force_set is not None:
            for force in force_set:
                force_data = {
                    "name": force.get("name"),
                    "type": force.tag, # e.g., "CoordinateActuator", "PointToPointSpring", etc.
                    "parameters": osu.parse_xml_element(force)
                }
                self.data["forces"].append(force_data)

        # ---------------------------------------------------------
        # PASS 5b: Sample the Millard2012 constitutive curves
        # ---------------------------------------------------------
        # Independent of `fit_muscle_paths`: these are the muscle's own
        # force-length/velocity curves, not its path, and a Millard muscle is
        # wrong without them however the path is obtained.
        curves = self._sample_millard_curves()
        if curves:
            forces_by_name = {f["name"]: f for f in self.data["forces"]}
            for name, fit in curves.items():
                if name in forces_by_name:
                    forces_by_name[name]["parameters"]["_fitted_curves"] = fit

        # ---------------------------------------------------------
        # PASS 6: Fit muscle-tendon-length polynomials vs. joint angle
        # (using the OpenSim API, one coordinate at a time)
        # ---------------------------------------------------------
        forces_by_name = {f["name"]: f for f in self.data["forces"]}
        for name, fit in self.muscle_paths.items():              # paths the model definition already contains
            if name in forces_by_name:
                forces_by_name[name]["parameters"]["_fitted_path"] = fit
        if self.fit_muscle_paths is not False:
            from biosym.model.actuators.actuator_parser import muscle_needs_fitted_path, muscle_path_fit_needed

            needing = [f for f in self.data["forces"] if muscle_needs_fitted_path(f.get("type"))]
            cached = {} if self.fit_muscle_paths else self._read_path_cache()
            for f in needing:
                if f["name"] in cached and "_fitted_path" not in f["parameters"]:
                    f["parameters"]["_fitted_path"] = cached[f["name"]]
            if self.fit_muscle_paths:
                todo = {f["name"] for f in needing}
            else:
                todo = {f["name"] for f in needing if muscle_path_fit_needed(True, f)}
            if todo:
                fitted = self._fit_muscle_paths(only=todo)
                for name, fit in fitted.items():
                    if name in forces_by_name:
                        forces_by_name[name]["parameters"]["_fitted_path"] = fit
                self._write_path_cache({f["name"]: f["parameters"]["_fitted_path"] for f in needing
                                        if "_fitted_path" in f["parameters"]})
        self.muscle_paths = {f["name"]: f["parameters"]["_fitted_path"] for f in self.data["forces"]
                             if "_fitted_path" in f.get("parameters", {})}

        if verbose:
            print(f"Parsed {len(self.data['bodies'])} bodies, {len(self.data['joints'])} joints.")
            print(f"Detected {len(self.data['contact_geometries'])} contact geometries.")
            print(f"Detected {len(self.data['forces'])} forces.")

    def _dependent_coordinates(self) -> dict:
        """Coordinates driven by a `CoordinateCouplerConstraint`, and their drivers.

        Returns {dependent_name: {"coordinate": independent_name, "scale": a,
        "offset": b}}, meaning `q_dependent = a * q_independent + b`.

        These are not degrees of freedom -- their value is a function of another
        coordinate -- but they are not nothing either: the body they carry (the
        patella, in Rajagopal2016) still moves, and welding it in place is only an
        approximation. Representing them as *driven* joints keeps the body moving
        with its driver while contributing no decision variable.

        Only `LinearFunction` couplers are supported; anything else (a SimmSpline
        coupler, or a coupler with several independent coordinates) raises, because
        silently mis-modelling a joint is worse than refusing the model.
        """
        constraints = self.model.getConstraintSet()
        driven = {}
        for i in range(constraints.getSize()):
            coupler = osim.CoordinateCouplerConstraint.safeDownCast(constraints.get(i))
            if coupler is None:
                continue

            independent = coupler.getIndependentCoordinateNames()
            if independent.getSize() != 1:
                raise NotImplementedError(
                    f"CoordinateCouplerConstraint '{coupler.getName()}' couples "
                    f"{independent.getSize()} independent coordinates; biosym supports one."
                )

            function = osim.LinearFunction.safeDownCast(coupler.getFunction())
            if function is None:
                raise NotImplementedError(
                    f"CoordinateCouplerConstraint '{coupler.getName()}' uses a "
                    f"{coupler.getFunction().getConcreteClassName()} coupling function; "
                    "biosym supports LinearFunction only."
                )
            coefficients = function.getCoefficients()
            # `scale_factor` multiplies the coupling function; it is not exposed as a
            # getter in every OpenSim build, so read it as a property when present.
            scale_factor = 1.0
            if coupler.hasProperty("scale_factor"):
                scale_factor = float(
                    osim.PropertyHelper.getValueDouble(coupler.getPropertyByName("scale_factor"))
                )
            scale = float(coefficients.get(0)) * scale_factor
            offset = float(coefficients.get(1))

            driven[coupler.getDependentCoordinateName()] = {
                "coordinate": independent.get(0),
                "scale": scale,
                "offset": offset,
            }
        return driven

    def _eliminate_dependent_coordinates(self, verbose=False) -> None:
        """Weld any joint whose every coordinate is driven by a coupler constraint.

        OpenSim expresses two different kinds of coupling differently, and only
        one of them survives translation on its own:

        - Coupling *within* a joint is folded into its `SpatialTransform` -- e.g.
          `walker_knee_r` drives all six of its axes from `knee_angle_r` alone
          (rotation1 linear, rotations 2/3 and translations 1/2 as SimmSplines).
          `custom_joint._build_flat_joints` already collapses that to one DOF.
        - Coupling *between* joints needs a separate body, so it becomes a
          `CoordinateCouplerConstraint` instead -- e.g. the patella hangs off
          `patellofemoral_r`, whose coordinate `knee_angle_r_beta` is tied to
          `knee_angle_r` by an identity `LinearFunction`.

        biosym has no kinematic-constraint support, so without this the second
        kind is imported as a free DOF: the kneecap floats, actuated by nothing
        and constrained by nothing.

        Eliminating the coordinate is exact here rather than an approximation,
        because the muscle-path polynomials are fitted from OpenSim *with* the
        constraint enforced (see `_fit_muscle_paths`), so the dependent
        coordinate's entire contribution to muscle-tendon length is already
        folded into the independent coordinate's polynomial. What is lost is only
        the welded body's motion relative to its parent, which affects inertia --
        negligible for a patella (0.086 kg of a 75 kg model).

        Joints with a mix of free and dependent coordinates are left alone and
        warned about, since welding them would silently remove real DOFs.
        """
        # Always present, so downstream code can test it without a getattr dance.
        self.data["driven_coordinates"] = {}

        driven = self._dependent_coordinates()
        if not driven:
            return

        for joint in self.data["joints"]:
            for coord in joint.get("coordinates", []):
                spec = driven.get(coord.get("name"))
                if spec is None:
                    continue
                # Annotate in place: the joint keeps its type, axes and frames, so
                # the body it carries still moves. Only its status as a degree of
                # freedom changes.
                # `poly` is the canonical form everything downstream reads;
                # scale/offset are kept because a coupler map is genuinely linear
                # and callers (and tests) reason about it that way.
                coord["driven_by"] = dict(spec, poly=[spec["offset"], spec["scale"]])
                self.data["driven_coordinates"][coord["name"]] = dict(spec)

        if self.data["driven_coordinates"]:
            described = ", ".join(
                f"{dep} = {s['scale']:g}*{s['coordinate']}"
                + (f" + {s['offset']:g}" if s["offset"] else "")
                for dep, s in sorted(self.data["driven_coordinates"].items())
            )
            print(f"Coupler constraints: {len(self.data['driven_coordinates'])} driven "
                  f"coordinate(s) -- {described}")

        missing = set(driven) - set(self.data["driven_coordinates"])
        if missing:
            raise ValueError(
                f"Coupler constraints reference coordinates that no joint defines: "
                f"{sorted(missing)}"
            )

    def _fit_transform_axis_polynomials(self, model, verbose: bool = True) -> None:
        """Express every TransformAxis as a polynomial in an *independent* coordinate.

        Each axis is annotated with `driver` (the coordinate its motion is a
        function of, or None if constant) and `poly` (ascending coefficients, so
        `axis_value = sum(poly[k] * q_driver**k)`).

        Two things have to happen together here, which is why this is one pass
        rather than a fit followed by a composition:

        * **Compose before fitting.** Rajagopal2016's patellofemoral axes are
          functions of `knee_angle_r_beta`, which a coupler constraint drives from
          `knee_angle_r`. Fitting in beta and composing afterwards would need
          polynomial composition; sampling `f(scale*q_knee + offset)` directly
          needs none, and is exact by construction.

        * **Fit over the driver's range.** `knee_angle_r_beta` is a constrained
          coordinate, so its own range is the +-99999 placeholder OpenSim gives
          such coordinates -- fitting across that is meaningless and was why the
          patella was the worst body in the model. The driver's range ([0, 120]
          degrees for the knee) is the interval the joint actually moves in.
        """
        joints_by_name = {}
        try:
            joint_set = model.getJointSet()
            for i in range(joint_set.getSize()):
                joints_by_name[joint_set.get(i).getName()] = joint_set.get(i)
        except Exception:
            return

        ranges = self._coordinate_ranges(model)
        defaults = self._coordinate_defaults(model)
        coords_by_name = {
            coord["name"]: coord
            for joint in self.data["joints"]
            for coord in joint.get("coordinates", [])
        }

        worst = (None, 0.0)
        for joint_data in self.data["joints"]:
            axes = joint_data.get("transform_axes")
            if not axes:
                continue
            transform = None
            osim_joint = joints_by_name.get(joint_data["name"])
            if osim_joint is not None and osim_joint.getConcreteClassName() == "CustomJoint":
                transform = osim.CustomJoint.safeDownCast(osim_joint).getSpatialTransform()

            for index, axis_entry in enumerate(axes):
                coord_name = axis_entry.get("coord")
                if coord_name is None:
                    axis_entry["driver"] = None
                    axis_entry["poly"] = [float(axis_entry.get("offset", 0.0))]
                    continue

                if transform is not None:
                    function = transform.getTransformAxis(index).getFunction()
                    def evaluate(x, _f=function):
                        return _f.calcValue(osim.Vector(1, float(x)))
                else:
                    # A UniversalJoint has fixed axes and no SpatialTransform; its
                    # relation to its coordinate is the identity.
                    scale = float(axis_entry.get("scale", 1.0))
                    offset = float(axis_entry.get("offset", 0.0))
                    def evaluate(x, _s=scale, _o=offset):
                        return _s * x + _o

                driven = coords_by_name.get(coord_name, {}).get("driven_by")
                if driven and driven["coordinate"] is None:
                    # Locked: the axis is a constant, whatever its function.
                    axis_entry["driver"] = None
                    axis_entry["poly"] = [float(evaluate(driven["offset"]))]
                    continue

                if driven:
                    driver = driven["coordinate"]
                    scale, offset = driven["scale"], driven["offset"]
                    sample = lambda x, _e=evaluate, _s=scale, _o=offset: _e(_s * x + _o)
                else:
                    driver = coord_name
                    sample = evaluate

                lo, hi = ranges.get(driver, (-3.15, 3.15))
                # Guard against OpenSim's placeholder ranges on coordinates that
                # never declared one.
                lo, hi = max(lo, -10.0), min(hi, 10.0)
                if not hi > lo:
                    lo, hi = -1.0, 1.0

                # Anchor at the driver's default value so the model's own
                # reference pose stays exact -- see osu.fit_polynomial.
                anchor = float(defaults.get(driver, 0.0))
                anchor = min(max(anchor, lo), hi)
                toolbox = None
                if self.transform_fit == "toolbox" and transform is not None and not driven:
                    toolbox = osu.toolbox_spline_polynomial(function)
                if toolbox is not None:
                    coefficients = toolbox
                    error = float(np.max(np.abs(
                        np.polynomial.polynomial.polyval(np.linspace(lo, hi, 200), coefficients)
                        - np.array([sample(float(v)) for v in np.linspace(lo, hi, 200)]))))
                else:
                    coefficients, error = osu.fit_polynomial(sample, lo, hi, anchor)
                axis_entry["driver"] = driver
                axis_entry["poly"] = [float(c) for c in coefficients]
                if error > worst[1]:
                    worst = (f"{joint_data['name']} axis {index}", error)

        if verbose and worst[0] is not None and worst[1] > 1e-9:
            print(f"Transform-axis polynomials: worst fit {worst[1]:.2e} "
                  f"({worst[0]})")

    def _coordinate_ranges(self, model) -> dict:
        """{coordinate name: (min, max)} straight from the OpenSim model."""
        ranges = {}
        try:
            cs = model.getCoordinateSet()
            for i in range(cs.getSize()):
                coord = cs.get(i)
                ranges[coord.getName()] = (float(coord.getRangeMin()),
                                           float(coord.getRangeMax()))
        except Exception:
            pass
        return ranges

    def _eliminate_locked_coordinates(self, verbose: bool = True) -> None:
        """Turn OpenSim's `locked` coordinates into constant-valued joints.

        A locked coordinate is pinned at its default value; OpenSim silently
        ignores `setValue` on one. It is therefore not a degree of freedom, and
        importing it as free hands the model motion its source does not have --
        eight extra DOFs on Rajagopal2016 (subtalar, mtp and wrist, both sides),
        every one of them a decision variable an optimiser is free to exploit.

        This reuses the driven-joint machinery rather than adding a third kind of
        non-DOF joint: a locked coordinate is just the degenerate affine map
        `q = 0 * (anything) + default_value`. The `None` driver marks it as
        constant, so the joint still contributes its fixed transform and its
        inertia while owning no coordinate and no acceleration.

        Locking is not the same as welding: the joint keeps its axis and holds a
        possibly non-zero angle or offset, which a weld would discard.
        """
        self.data["locked_coordinates"] = {}

        for joint in self.data["joints"]:
            for coord in joint.get("coordinates", []):
                if not coord.get("locked"):
                    continue
                value = float(coord.get("default_value", 0.0))
                coord["driven_by"] = {"coordinate": None, "scale": 0.0,
                                      "offset": value, "poly": [value]}
                self.data["locked_coordinates"][coord["name"]] = value

        if self.data["locked_coordinates"] and verbose:
            described = ", ".join(
                f"{name}={value:g}"
                for name, value in sorted(self.data["locked_coordinates"].items())
            )
            print(f"Locked coordinates: {len(self.data['locked_coordinates'])} held "
                  f"constant, not imported as DOFs -- {described}")

    def _fold_constant_axes(self, joint_data) -> None:
        """Absorb constant TransformAxis offsets into the joint's parent offset.

        A TransformAxis with no driving coordinate but a non-zero `Constant`
        function is a *fixed* part of the joint transform, not a degree of freedom.
        Nothing downstream can carry it -- biosym's elementary joints all need a
        coordinate -- so it has to be folded into the joint's geometry here or it is
        simply lost. Rajagopal2016's patellofemoral joints each hide 2.75 mm this
        way, which is what remained of the patella error after its coupled
        translation axes were restored.

        The axis is a joint-frame quantity while `parent_offset` is measured in the
        parent body, hence the rotation by `parent_orientation`.

        A constant *rotation* axis would need the same treatment on
        `parent_orientation`, composed rather than added. No model in use has one,
        so it raises instead of being silently dropped a second time.
        """
        offset = np.zeros(3)
        for index, axis_entry in enumerate(joint_data.get("transform_axes", [])):
            if axis_entry.get("coord") is not None:
                continue
            value = float(axis_entry.get("offset", 0.0))
            slope = float(axis_entry.get("scale", 0.0))
            if abs(value) < 1e-12:
                continue
            if abs(slope) > 1e-12:
                raise NotImplementedError(
                    f"Joint '{joint_data['name']}': axis {index} has no driving "
                    f"coordinate yet its {axis_entry.get('function')} varies "
                    f"(slope {slope:g}). There is nothing for it to vary with."
                )
            if axis_entry["role"] == "rotation":
                raise NotImplementedError(
                    f"Joint '{joint_data['name']}': axis {index} applies a constant "
                    f"rotation of {value:g} rad with no driving coordinate, which "
                    "biosym cannot represent."
                )
            offset += value * np.asarray(axis_entry["axis"], dtype=float)

        if not offset.any():
            return
        rotation = uf.rotation_matrix_xyz(
            np.asarray(joint_data["parent_orientation"], dtype=float))
        joint_data["parent_offset"] = np.round(
            np.asarray(joint_data["parent_offset"], dtype=float) + rotation @ offset,
            10).tolist()

    def _coordinate_defaults(self, model) -> dict:
        """{coordinate name: default value}, cached for the whole parse.

        Used as the linearisation point for nonlinear TransformAxis functions, so
        it has to cover the *model's* coordinates: a CustomJoint's axis can be
        driven by a coordinate that belongs to a different joint.
        """
        if getattr(self, "_coord_defaults_cache", None) is None:
            defaults = {}
            try:
                cs = model.getCoordinateSet()
                for i in range(cs.getSize()):
                    coord = cs.get(i)
                    defaults[coord.getName()] = float(coord.getDefaultValue())
            except Exception:
                defaults = {}
            self._coord_defaults_cache = defaults
        return self._coord_defaults_cache

    def _coupled_coordinates(self) -> set:
        """Names of coordinates whose value a kinematic constraint depends on.

        Setting one of these needs `Coordinate::setValue(..., enforceConstraints=True)`,
        which runs a full `Model::assemble` (an AssemblySolver IK solve) costing
        ~15 ms against ~0.03 ms without -- a 500x difference that dominates the
        whole path fit. Every *other* coordinate can skip enforcement with no
        effect on muscle length (measured: 4.5e-7 m, i.e. numerical noise, versus
        2.8e-3 m for a coupled one).

        Returns the empty set only when the model has no constraints at all. Any
        constraint type this cannot introspect is handled conservatively by
        returning every coordinate name, so enforcement stays on.
        """
        constraints = self.model.getConstraintSet()
        if constraints.getSize() == 0:
            return set()

        coupled = set()
        for i in range(constraints.getSize()):
            # ConstraintSet hands back the base Constraint, which has none of the
            # coupler accessors -- it must be downcast to see them.
            coupler = osim.CoordinateCouplerConstraint.safeDownCast(constraints.get(i))
            if coupler is None:
                # Some other constraint type: do not guess which coordinates it
                # ties together, keep enforcement on everywhere.
                coord_set = self.model.getCoordinateSet()
                return {coord_set.get(ci).getName() for ci in range(coord_set.getSize())}
            names = coupler.getIndependentCoordinateNames()
            coupled.update(names.get(k) for k in range(names.getSize()))
            coupled.add(coupler.getDependentCoordinateName())
        return coupled

    # Total polynomial degree of the path fit. Chosen by measurement:
    # `scratch/sweep_path_fit_config.py` scores candidate configurations on
    # held-out poses against OpenSim, and degree is the dominant term over the
    # range that matters -- 3 to 7 takes the gait-regime moment-arm p95 error
    # from 28.9 mm to 5.5 mm.
    #
    # **Degree 7 is a ceiling, not a maximum, and raising it is a trap.** Every
    # average keeps improving past it while the worst case gets worse, because
    # the cure for Runge oscillation is sample placement, not more terms. At
    # degree 8 the near-pose moment-arm error improves (2.6% -> 1.8% at 20 deg
    # from the default pose) while the error at the *range limits* climbs from
    # 91.9 mm to 102.3 mm and `vas_lat`'s knee moment arm goes sign-wrong again
    # (-63.7 mm against OpenSim's +14.9 mm) -- reintroducing precisely the
    # defect this fit exists to remove.
    #
    # Note also that the turning point moved: on an 11-muscle subset degree 8
    # still looked like the best choice and the regression only appeared at
    # degree 9. Verify any change on the whole muscle set with
    # `scratch/diagnose_moment_arm_error.py`, which samples the limits
    # themselves -- the `gait` and `full` regimes will report an improvement.
    #
    # The cost is term count, C(k+d, k): 8, 36, 120, 330 for k = 1..4. That is
    # why `Millard2012` groups muscles by crossing count rather than padding all
    # of them to the widest -- 14 of gait3d's 92 muscles cross four coordinates,
    # and padding would make the other 78 pay 330 terms each.
    _FIT_DEGREE_BY_NCROSS = {1: 7, 2: 7, 3: 7, 4: 7}
    _FIT_DEGREE_FALLBACK = 5  # k >= 5; no muscle in gait3d reaches this

    # Samples per coordinate axis, at Chebyshev-Lobatto positions (see
    # `_fit_one_muscle_path`). 11 points determines a degree-7 polynomial along
    # each axis with room to spare; the surplus is there because Chebyshev nodes
    # cluster at the ends, so the middle of the range is the part that goes
    # short. The grid is n^k, so this also sets the fit's runtime: 14641 poses
    # for a k = 4 muscle at ~0.09 ms each. Sampling length only (see
    # `moment_arm_weight`) is what keeps that affordable -- `computeMomentArm`
    # costs about twice what `getLength` does.
    _FIT_GRID_BY_NCROSS = {1: 15, 2: 13, 3: 11, 4: 11}
    _FIT_GRID_FALLBACK = 7

    # The path fit of the BioMAC-Sim-Toolbox (`path_fit="toolbox"`): stepwise regression of a polynomial of the
    # coordinates themselves on the OpenSim moment arms, sampled on a uniform grid. Values of Gait3d/computeMomentArms.m.
    _TOOLBOX_FIT = {"steps": 6, "order": 4, "relerror": 0.05, "maxterms": 40, "minerrorchange": 0.01}

    # The four curves of a Millard2012EquilibriumMuscle, as (accessor, argument
    # meaning). The argument differs per curve and is *not* interchangeable:
    # normalized fibre length, normalized fibre velocity, normalized tendon
    # length. Getting one wrong is silent -- the curve still evaluates.
    _MILLARD_CURVES = (
        ("active_force_length", "getActiveForceLengthCurve", "normalized fibre length"),
        ("fiber_force_length", "getFiberForceLengthCurve", "normalized fibre length"),
        ("tendon_force_length", "getTendonForceLengthCurve", "normalized tendon length"),
        ("force_velocity", "getForceVelocityCurve", "normalized fibre velocity"),
    )

    # Knots per curve. Error falls as h^6 and **knot count costs storage, not
    # evaluation time** -- the gather in `Millard2012._eval_curve` reads
    # (n_muscles, n_samples, 6) whatever the table size -- so this is set well
    # past the point of diminishing returns. Measured against OpenSim's own
    # curves (`scratch/check_millard_curve_fit.py`), worst case over all four:
    #
    #     knots   value err   slope err   bytes/muscle
    #        65     1.5e-04     1.7e-02          12 KB
    #       257     7.2e-08     4.6e-05          49 KB
    #       513     6.6e-09     7.2e-06          98 KB
    #
    # 257 is 4.5 MB across gait3d's 92 muscles and already far below any
    # physically meaningful difference.
    _MILLARD_CURVE_KNOTS = 257

    def _sample_millard_curves(self) -> dict:
        """Sample each Millard muscle's own constitutive curves for JAX evaluation.

        OpenSim's `Millard2012EquilibriumMuscle` builds its four curves as
        piecewise **quintic Bezier** splines (`SmoothSegmentedFunction`). Those
        cannot be evaluated directly in JAX: the Bezier is *parametric* -- `x(u)`
        and `y(u)` -- so getting `y` at a given `x` needs a Newton inversion of
        `x(u)`. An iterative root-find inside a collocation constraint means
        either unrolled iterations that the Jacobian differentiates through, or
        implicit-differentiation machinery. Neither is worth it.

        So this samples the curve OpenSim actually has and hands back a
        piecewise **quintic Hermite** spline in `x` directly: value, first and
        second derivative are matched at every knot, which is C2 -- the same
        smoothness class as the Bezier it replaces, and the property that
        distinguishes these curves from Thelen's C0/C1 branch points.

        Sampling is per muscle, not per model, because a muscle's curve objects
        reflect whatever its `.osim` block overrides. Reading them back from the
        loaded model picks that up automatically, the same way the path fit
        samples each muscle's own geometry.

        **Outside the domain OpenSim extrapolates linearly**, and that region is
        load-bearing physics rather than a fallback: the tendon curve's domain
        ends at normalized length 1.0371 with value 0.667, and the linear region
        carries it to exactly 1.0 at the muscle's `strain_at_one_norm_force`.
        The endpoint value and slope are stored so evaluation reproduces it.
        Being linear, it is also bounded -- which is what makes these curves
        structurally immune to the overflow that broke Thelen's exponential
        tendon (`muscle_model_review.md`, C4).

        Returns
        -------
        dict
            `{muscle_name: {curve_name: {"lo", "hi", "coeffs", "end_value",
            "end_slope"}}}`, empty when the model has no Millard muscles.
            `coeffs` is (n_intervals, 6), lowest power first, in the interval's
            local coordinate `t = (x - lo)/dx - i`. `end_value`/`end_slope` are
            two-element lists for the low and high sides.
        """
        muscles = self.model.getMuscles()
        out = {}
        with _suppress_native_output():
            self.model.initSystem()
            for mi in range(muscles.getSize()):
                millard = osim.Millard2012EquilibriumMuscle.safeDownCast(muscles.get(mi))
                if millard is None:
                    continue
                fitted = {}
                for key, accessor, _arg in self._MILLARD_CURVES:
                    fitted[key] = self._sample_one_curve(getattr(millard, accessor)())
                out[muscles.get(mi).getName()] = fitted
        return out

    def _sample_one_curve(self, curve) -> dict:
        """One curve as a C2 quintic Hermite spline plus its linear tails."""
        domain = curve.getCurveDomain()
        lo, hi = float(domain.get(0)), float(domain.get(1))
        n_knots = self._MILLARD_CURVE_KNOTS
        xs = np.linspace(lo, hi, n_knots)
        dx = (hi - lo) / (n_knots - 1)

        v = np.array([curve.calcValue(float(x)) for x in xs])
        d1 = np.array([curve.calcDerivative(float(x), 1) for x in xs])
        d2 = np.array([curve.calcDerivative(float(x), 2) for x in xs])

        # Quintic Hermite per interval, in the local coordinate t in [0, 1].
        # Derivatives are scaled by the interval width so the fit is in t:
        # dv/dt = dx * dv/dx, d2v/dt2 = dx^2 * d2v/dx2.
        #
        # Solved as a 6x6 system rather than written out from the Hermite basis
        # -- the matrix is the same for every interval, so it is inverted once,
        # and this cannot be got subtly wrong the way transcribed basis
        # polynomials can.
        basis = np.array([
            [1, 0, 0, 0, 0, 0],     # p(0)
            [0, 1, 0, 0, 0, 0],     # p'(0)
            [0, 0, 2, 0, 0, 0],     # p''(0)
            [1, 1, 1, 1, 1, 1],     # p(1)
            [0, 1, 2, 3, 4, 5],     # p'(1)
            [0, 0, 2, 6, 12, 20],   # p''(1)
        ], dtype=float)
        rhs = np.stack([
            v[:-1], d1[:-1] * dx, d2[:-1] * dx * dx,
            v[1:], d1[1:] * dx, d2[1:] * dx * dx,
        ])                                            # (6, n_intervals)
        coeffs = np.linalg.solve(basis, rhs).T        # (n_intervals, 6)

        return {
            "lo": lo, "hi": hi,
            "coeffs": coeffs.tolist(),
            "end_value": [float(v[0]), float(v[-1])],
            "end_slope": [float(d1[0]), float(d1[-1])],
        }

    _PATH_CACHE_VERSION = 1

    def _path_cache_file(self):
        """File of the cached muscle-path fits of this model file (named by a hash of the file and the fit settings)."""
        import hashlib
        import json

        settings = {"version": self._PATH_CACHE_VERSION, "fit": [self._FIT_DEGREE_BY_NCROSS, self._FIT_GRID_BY_NCROSS,
                                                                 self._FIT_DEGREE_FALLBACK, self._FIT_GRID_FALLBACK]}
        with open(self.model_file, "rb") as f:
            hasher = hashlib.sha256(f.read())
        hasher.update(json.dumps(settings, sort_keys=True, default=str).encode())
        root = os.environ.get("BIOSYM_CACHE_DIR", os.path.expanduser("~/.biosym"))
        return os.path.join(root, "muscle_paths", f"{hasher.hexdigest()[:24]}.json")

    def _read_path_cache(self):
        """Cached muscle-path fits ``{name: fit}`` of this model file; empty when there are none."""
        import json

        try:
            with open(self._path_cache_file()) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _write_path_cache(self, fits):
        """Store muscle-path fits ``{name: fit}`` for the next build of this model file (merged with those cached)."""
        import json

        path = self._path_cache_file()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            merged = {**self._read_path_cache(), **fits}
            with open(path + ".tmp", "w") as f:
                json.dump(merged, f, default=float)
            os.replace(path + ".tmp", path)
        except OSError as e:
            print(f"OsimParser: could not cache the muscle paths ({e}).")

    def _fit_muscle_paths(self, range_fraction: float = 1.0,
                          moment_arm_weight: float = 0.0, path_fit: str = "full", only=None) -> dict:
        """Fit muscle-tendon length vs. joint angle polynomials for every OpenSim muscle.

        For each muscle, `computeMomentArm` at the model's default pose says which
        coordinates it crosses; the muscle's path is then fitted as a **single
        multivariate polynomial** in those `k` coordinates jointly, sampled on a
        grid over them and solved by least squares. Moment arm is the analytic
        derivative of that polynomial, so length and moment arm cannot disagree.

        This replaces an additively separable fit -- one 1-D degree-5 polynomial
        per crossed coordinate, summed -- which had two defects, both measured
        against OpenSim:

        * **No cross terms.** Summing per-coordinate polynomials asserts that a
          muscle's hip flexion moment arm does not depend on hip abduction. 58 of
          gait3d's 92 muscles cross three coordinates. Cost was 6.3% moment-arm
          error at +/-20 deg from the fit pose and 10.2% at +/-30 deg.
        * **A derivative that was never fitted.** A polynomial's derivative is at
          its worst where its value is still acceptable, and at range endpoints
          it was badly wrong -- `vas_lat` came out at -52.6 mm about the knee
          where OpenSim says +14.9 mm, a sign error, in a muscle whose moment arm
          never actually reverses.

        Both are fixed by the multivariate basis at sufficient degree, and the
        measured result beats the separable fit at every crossing count in both
        regimes (see `scratch/sweep_path_fit_config.py` for the comparison):
        full-range length p95 error falls from 80.5 mm to 5.1 mm, and near-pose
        moment-arm p95 from 13.2 mm to 5.3 mm.

        Sampling `computeMomentArm` and fitting length and derivative *jointly*
        was tried and is **not** used, because it measured worse where it
        matters: adding derivative rows at weight 1.0 moved the near-pose
        moment-arm p95 error from 10.4 mm to 12.1 mm and the length p95 from
        3.8 mm to 4.5 mm. The derivative observations are spread over the whole
        declared range, so they buy accuracy at extreme poses by spending it in
        the middle, where a gait cycle lives. `moment_arm_weight` keeps the
        option available and defaults to off.

        Note that no sign convention is imposed on the fitted moment arm.
        Some muscles genuinely reverse sign near the ends of a coordinate's range
        (`iliacus` about hip flexion, `quad_fem` about hip adduction, both
        confirmed against OpenSim); others never do. OpenSim's own values are the
        only reference used.

        Parameters
        ----------
        range_fraction : float
            Fraction of each coordinate's OpenSim range, centred on its default
            value, to fit over. 1.0 (the default) fits the full declared range.
            Below 1.0 the polynomial becomes an extrapolation outside the fitted
            window, so the interval actually used is recorded per coordinate in
            the returned `"ranges"` -- lowering this trades extrapolation quality
            at extreme poses for accuracy in the middle, which is the useful
            trade when a hip's declared range spans +/-120 deg and gait uses a
            fraction of it.
        moment_arm_weight : float
            Weight of the `dL/dq_j = -computeMomentArm_j` derivative
            observations relative to the length observations. 0.0 (the default)
            omits them entirely, which is both more accurate near the default
            pose and roughly twice as fast to sample; see above. Both residuals
            are in metres and of comparable magnitude, so 1.0 would weight them
            equally.
        path_fit : {"full", "toolbox"}
            ``"full"`` (default) is the multivariate fit described above. ``"toolbox"`` copies the
            BioMAC-Sim-Toolbox: stepwise regression on the moment arms with at most `_TOOLBOX_FIT` terms of total
            degree 4, written in the coordinates themselves (``q0`` zero, ``L0`` the length with the crossed
            coordinates at zero). It needs far fewer terms; ``range_fraction`` and ``moment_arm_weight`` do not apply.

        only : set of str or None
            Names of the muscles to fit; ``None`` (default) fits every muscle of the model.

        Returns
        -------
        dict
            {muscle_name: {"L0", "coords", "q0", "exponents", "coeffs", "ranges"}}:

            * ``coords``    -- the `k` crossed coordinate names, in fit order.
            * ``q0``        -- their default values; the polynomial is written in
              the centred variables `u_j = q_j - q0_j`, which keeps the monomial
              basis well conditioned and makes `L0` the length at the default pose.
            * ``exponents`` -- (n_terms, k) integer exponents, one row per monomial.
            * ``coeffs``    -- (n_terms,) coefficients, so
              `Lm(q) = L0 + sum_t coeffs[t] * prod_j u_j ** exponents[t, j]`
              and `moment_arm_j = -dLm/dq_j` of that same expression.
            * ``ranges``    -- {coord: [lo, hi]} actually sampled.

            The constant monomial is folded into ``L0`` rather than kept as a
            term, so `L0` is the *fitted* length at the default pose (a
            least-squares-optimal offset) rather than the single sampled value
            there. Muscles crossing nothing get no terms and a constant length.
        """
        muscles = self.model.getMuscles()
        coord_set = self.model.getCoordinateSet()
        n_coords = coord_set.getSize()

        with _suppress_native_output():
            state = self.model.initSystem()
            default_values = [coord_set.get(ci).getDefaultValue() for ci in range(n_coords)]

            # Assemble the default pose once, then snapshot its generalized
            # coordinates. Coordinate::setValue defaults to enforceConstraints=True,
            # which runs a full Model::assemble (an AssemblySolver IK solve) per
            # call -- resetting coordinate-by-coordinate before every sample costs
            # n_coords assembly solves each time, which dominates the whole fit
            # (minutes, for a model with many coordinates and muscles). Restoring
            # Q wholesale is equivalent, because the snapshot is taken *from* the
            # assembled default pose, and costs no solve at all.
            for ci in range(n_coords):
                coord_set.get(ci).setValue(state, default_values[ci])
            self.model.realizePosition(state)
            default_q = osim.Vector(state.getQ())

            def _reset_to_default():
                state.setQ(default_q)
                self.model.realizePosition(state)

            coupled = self._coupled_coordinates()

            fitted = {}
            for mi in range(muscles.getSize()):
                muscle = muscles.get(mi)
                name = muscle.getName()
                if only is not None and name not in only:
                    continue

                _reset_to_default()
                L_default = float(muscle.getLength(state))

                crossed = [
                    ci for ci in range(n_coords)
                    if abs(muscle.computeMomentArm(state, coord_set.get(ci))) > 1e-6
                    and coord_set.get(ci).getRangeMax() > coord_set.get(ci).getRangeMin()
                ]

                if path_fit == "toolbox":
                    fitted[name] = self._fit_one_muscle_path_toolbox(
                        muscle, state, crossed, coord_set, coupled, _reset_to_default, L_default)
                else:
                    fitted[name] = self._fit_one_muscle_path(
                        muscle, state, crossed, coord_set, default_values, coupled,
                        _reset_to_default, L_default, range_fraction, moment_arm_weight)

            _reset_to_default()

        return fitted

    def _fit_one_muscle_path(self, muscle, state, crossed, coord_set, default_values,
                             coupled, reset_to_default, L_default,
                             range_fraction, moment_arm_weight,
                             cross_degree=None) -> dict:
        """One muscle's multivariate path fit. See `_fit_muscle_paths`."""
        k = len(crossed)
        if k == 0:
            return {"L0": L_default, "coords": [], "q0": [],
                    "exponents": [], "coeffs": [], "ranges": {}}

        degree = self._FIT_DEGREE_BY_NCROSS.get(k, self._FIT_DEGREE_FALLBACK)
        n_grid = self._FIT_GRID_BY_NCROSS.get(k, self._FIT_GRID_FALLBACK)

        coords = [coord_set.get(ci) for ci in crossed]
        names = [c.getName() for c in coords]
        q0 = np.array([default_values[ci] for ci in crossed])
        # Constraint enforcement is per *pose*, not per coordinate. Passing
        # enforceConstraints=True to each `setValue` would run one full
        # Model::assemble per coordinate per sample; setting them all without
        # enforcement and assembling once at the end is equivalent and costs a
        # single solve. Only needed when the muscle crosses a coordinate a
        # kinematic constraint depends on (see `_coupled_coordinates`).
        enforce = any(n in coupled for n in names)

        axes, ranges = [], {}
        for j, coord in enumerate(coords):
            lo, hi = coord.getRangeMin(), coord.getRangeMax()
            if range_fraction < 1.0:
                half = 0.5 * range_fraction * (hi - lo)
                lo, hi = max(lo, q0[j] - half), min(hi, q0[j] + half)
            # Chebyshev-Lobatto nodes, not uniform spacing. A degree-7
            # polynomial fitted on a uniform grid exhibits Runge oscillation,
            # which is largest exactly at the ends of the interval -- and the
            # ends of a coordinate's range are its IPOPT variable bounds, so the
            # optimiser can sit precisely there. Measured on a uniform grid,
            # `vas_lat`'s knee moment arm came out at -104.9 mm where OpenSim
            # says +14.9 mm: the same sign error this fit exists to remove.
            # Clustering samples towards the ends is what suppresses that.
            # Both endpoints are included, so the fitted interval is unchanged.
            mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
            axes.append(mid + half * np.cos(np.linspace(np.pi, 0.0, n_grid)))
            ranges[names[j]] = [float(lo), float(hi)]

        grid = np.stack([g.reshape(-1) for g in np.meshgrid(*axes, indexing="ij")], axis=1)
        n_pts = grid.shape[0]

        lengths = np.empty(n_pts)
        moment_arms = np.empty((n_pts, k)) if moment_arm_weight > 0 else None
        for s in range(n_pts):
            reset_to_default()
            for j, coord in enumerate(coords):
                coord.setValue(state, float(grid[s, j]), False)
            if enforce:
                self.model.assemble(state)
            self.model.realizePosition(state)
            lengths[s] = muscle.getLength(state)
            if moment_arms is not None:
                for j, coord in enumerate(coords):
                    moment_arms[s, j] = muscle.computeMomentArm(state, coord)

        # The constant monomial is dropped and the *offset* from the default pose
        # is fitted, so the polynomial vanishes at the default pose by
        # construction and `L0` is reproduced there exactly. This is not
        # cosmetic: fitting the constant by least squares alongside everything
        # else left 4.6 mm of length error at the default pose -- more than the
        # tendon slack length's entire elastic range -- because a least-squares
        # constant answers to the whole sampled domain rather than to the pose
        # the model actually sits at.
        exponents = _monomial_exponents(k, degree, cross_degree)
        exponents = exponents[exponents.sum(axis=1) > 0]    # (n_terms, k)
        u = grid - q0[None, :]                              # centred coordinates

        # Row block 1: the length observations, one row per grid point.
        #   sum_t c_t * prod_j u_j^e_tj = L(q_s) - L0
        A_len = np.prod(u[:, None, :] ** exponents[None, :, :], axis=2)  # (n_pts, n_terms)
        A, b = A_len, lengths - L_default

        if moment_arm_weight > 0:
            # Row block 2: the derivative observations, k rows per grid point.
            #   sum_t c_t * d/du_j prod_i u_i^e_ti = -moment_arm_j
            # d/du_j of a monomial is e_tj * u_j^(e_tj - 1) * prod_{i != j}
            # u_i^e_ti; the exponent is clamped at 0 for the e_tj = 0 terms,
            # whose leading factor of e_tj zeroes them anyway.
            A_deriv = np.empty((n_pts, k, exponents.shape[0]))
            for j in range(k):
                e_shift = exponents.copy()
                e_shift[:, j] = np.maximum(e_shift[:, j] - 1, 0)
                A_deriv[:, j, :] = (exponents[None, :, j]
                                    * np.prod(u[:, None, :] ** e_shift[None, :, :], axis=2))
            A = np.concatenate([A, moment_arm_weight * A_deriv.reshape(n_pts * k, -1)])
            b = np.concatenate([b, moment_arm_weight * (-moment_arms).reshape(-1)])

        # Pin the *derivative* at the default pose to OpenSim's own moment arm
        # there. dLm/du_j at u = 0 is exactly the coefficient of the monomial
        # u_j, so this is an assignment rather than a constraint to be solved
        # for: fix those k coefficients and fit the rest to what is left.
        #
        # This is not the same thing as `moment_arm_weight`, which measured
        # worse. That spreads derivative observations over the whole declared
        # range and buys accuracy at extreme poses by spending it in the middle.
        # This spends nothing -- it pins one point, the one the model sits at,
        # and it is what recovers the near-pose accuracy that Chebyshev spacing
        # costs by clustering its samples towards the ends.
        single = [int(np.flatnonzero(row)[0]) if np.count_nonzero(row) == 1
                  and row.sum() == 1 else -1 for row in exponents]
        linear_terms = {j: t for t, j in enumerate(single) if j >= 0}
        if linear_terms:
            reset_to_default()
            ma0 = np.array([muscle.computeMomentArm(state, c) for c in coords])
            fixed = np.zeros(exponents.shape[0])
            for j, t in linear_terms.items():
                fixed[t] = -ma0[j]
            free = np.ones(exponents.shape[0], dtype=bool)
            free[list(linear_terms.values())] = False
            coeffs = fixed.copy()
            coeffs[free], *_ = np.linalg.lstsq(A[:, free], b - A @ fixed, rcond=None)
        else:
            coeffs, *_ = np.linalg.lstsq(A, b, rcond=None)

        return {
            "L0": float(L_default),
            "coords": names,
            "q0": q0.tolist(),
            "exponents": exponents.tolist(),
            "coeffs": coeffs.tolist(),
            "ranges": ranges,
        }

    def _fit_one_muscle_path_toolbox(self, muscle, state, crossed, coord_set, coupled, reset_to_default, L_default):
        """
        One muscle's path as the BioMAC-Sim-Toolbox fits it (``Gait3d/computeMomentArms.m``).

        The moment arms of the crossed coordinates are sampled on a uniform grid of ``steps`` values per coordinate
        over its range, and ``-moment_arm = dL/dq`` is regressed on the derivatives of all monomials of total degree
        1..``order`` by `_stepwise_select`. The polynomial is in the coordinates themselves, so ``q0`` is zero and
        ``L0`` the length with the crossed coordinates at zero.
        """
        k = len(crossed)
        coords = [coord_set.get(ci) for ci in crossed]
        names = [c.getName() for c in coords]
        if k == 0:
            return {"L0": L_default, "coords": [], "q0": [], "exponents": [], "coeffs": [], "ranges": {}}
        cfg = self._TOOLBOX_FIT
        enforce = any(n in coupled for n in names)
        axes = [np.linspace(c.getRangeMin(), c.getRangeMax(), cfg["steps"]) for c in coords]
        ranges = {n: [float(a[0]), float(a[-1])] for n, a in zip(names, axes)}
        grid = np.stack([g.reshape(-1) for g in np.meshgrid(*axes, indexing="ij")], axis=1)
        n_pts = grid.shape[0]

        def pose(values):
            reset_to_default()
            for coord, v in zip(coords, values):
                coord.setValue(state, float(v), False)
            if enforce:
                self.model.assemble(state)
            self.model.realizePosition(state)

        moment_arms = np.empty((n_pts, k))
        for s in range(n_pts):
            pose(grid[s])
            for j, coord in enumerate(coords):
                moment_arms[s, j] = muscle.computeMomentArm(state, coord)
        pose(np.zeros(k))
        length_at_zero = float(muscle.getLength(state))
        reset_to_default()

        exponents = _monomial_exponents(k, cfg["order"])
        exponents = exponents[exponents.sum(axis=1) > 0]
        blocks = []
        for j in range(k):
            shifted = exponents.copy()
            shifted[:, j] = np.maximum(shifted[:, j] - 1, 0)
            blocks.append(exponents[None, :, j] * np.prod(grid[:, None, :] ** shifted[None, :, :], axis=2))
        A, b = np.concatenate(blocks), -moment_arms.T.reshape(-1)
        chosen, coeffs = _stepwise_select(A, b, cfg["maxterms"], cfg["relerror"], cfg["minerrorchange"])
        return {"L0": length_at_zero, "coords": names, "q0": [0.0] * k, "exponents": exponents[chosen].tolist(),
                "coeffs": coeffs.tolist(), "ranges": ranges}

    # Utility function for converting parsed Bodies
    def convert_body_frame(self, body):
        # Convert a body's origin to the joint origin to which it is a child
        
        # Find the parent_joint where this body is a child
        joint = None
        for j in body.get("joints", []):
            if j.get("child") == body["name"]:
                joint = j
                break
        
        # If there is no parent_joint return as is
        if not joint:
            body["body_offset"] = [0.0, 0.0, 0.0]
            body["body_orientation"] = [0.0, 0.0, 0.0]
            return body
        
        # Extract OpenSim joint offsets and orientations
        child_offset = np.array(joint.get("child_offset", [0.0, 0.0, 0.0]), dtype=float)
        child_orient = np.array(joint.get("child_orientation", [0.0, 0.0, 0.0]))

        # OpenSim's child_orientation defines the joint frame relative to the body frame
        # Therefore, using the rotation_matrix_xyz we calculate the rot_joint_to_body
        rot_joint_to_body = uf.rotation_matrix_xyz(child_orient)

        # Transform the body COM position
        com_old = np.array(body.get("com", [0.0, 0.0, 0.0]), dtype=float)
        com_new = (rot_joint_to_body.T) @ (com_old - child_offset)
        com_new[np.abs(com_new) < 1e-7] = 0.0

        # Transform the inertia tensor
        inertia_old = body.get("inertia", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        inertia_old_mat = osu.inertia_list_to_mat(inertia_old)
        inertia_new_mat = (rot_joint_to_body.T) @ inertia_old_mat @ rot_joint_to_body
        inertia_new_mat[np.abs(inertia_new_mat) < 1e-7] = 0.0
        inertia_new = osu.inertia_mat_to_list(inertia_new_mat)

        # Update the dictionary
        body["com"] = com_new.tolist()
        body["inertia"] = inertia_new
        body["body_offset"] = joint.get("parent_offset", [0.0, 0.0, 0.0])
        body["body_orientation"] = joint.get("parent_orientation", [0.0, 0.0, 0.0])

        # Transform Outgoing Joints
        # Since we moved this body's origin, any joint that considers this body as its "parent"
        # must have its parent_offset and parent_orientation updated
        for j_out in self.data["joints"]:
            if j_out["parent"] == body["name"]:
                # Get the old offset and orientation relative to the old body origin
                parent_offset_old = np.array(j_out.get("parent_offset", [0.0, 0.0, 0.0]), dtype=float)
                parent_orientation_old = np.array(j_out.get("parent_orientation", [0.0, 0.0, 0.0]))

                # Calculate the new offset
                parent_offset_new = (rot_joint_to_body.T) @ (parent_offset_old - child_offset)
                parent_offset_new[np.abs(parent_offset_new) < 1e-7] = 0.0

                # Calculate the new orientation
                R_old = uf.rotation_matrix_xyz(parent_orientation_old)
                R_new = (rot_joint_to_body.T) @ R_old
                R_new[np.abs(R_new) < 1e-7] = 0.0
                # Convert back to XYZ
                parent_orientation_new = uf.rot_mat_to_xyz(R_new)
                parent_orientation_new[np.abs(parent_orientation_new) < 1e-7] = 0.0

                # Overwrite the outgoing joint's parent data
                j_out["parent_offset"] = parent_offset_new.tolist()
                j_out["parent_orientation"] = parent_orientation_new.tolist()

        # Transform Contact Geometries
        # Since we moved this body's origin, any contact geometry attached to this body must have its 
        # location and orientation updated
        for cg in self.data["contact_geometries"]:
            if cg.get("parent_body") == body["name"]:
                # Get the location and orientation relative to the old body origin
                loc_old = np.array(cg.get("location", [0.0, 0.0, 0.0]), dtype=float)
                orient_old = np.array(cg.get("orientation", [0.0, 0.0, 0.0]))

                # Calculate the new location
                loc_new = (rot_joint_to_body.T) @ (loc_old - child_offset)
                loc_new[np.abs(loc_new) < 1e-7] = 0.0

                # Calculate the new orientation
                R_cg_old = uf.rotation_matrix_xyz(orient_old)
                R_cg_new = (rot_joint_to_body.T) @ R_cg_old
                R_cg_new[np.abs(R_cg_new) < 1e-7] = 0.0
                # Convert back to XYZ
                orient_new = uf.rot_mat_to_xyz(R_cg_new)
                orient_new[np.abs(orient_new) < 1e-7] = 0.0

                # Overwrite the contact geometry's data
                cg["location"] = loc_new.tolist()
                cg["orientation"] = orient_new.tolist()

        return body
    
    # ---------------------------------------------------------
    # Getter Methods (Required by BaseParser contract)
    # ---------------------------------------------------------
    def get_n_bodies(self): # Returns the number of bodies in the model
        return len(self.data["bodies"])
    
    def get_bodies(self): # Returns the list of bodies in the model
        return self.data["bodies"]
    
    def get_n_joints(self): # Returns the number of joints in the model
        return len(self.data["joints"])
    
    def get_joints(self): # Returns the list of joints in the model
        return self.data["joints"]
    
    def get_n_sites(self): # Returns the number of sites in the model
        return len(self.data["sites"])
    
    def get_sites(self): # Returns the list of sites in the model
        return self.data["sites"]
    
    def get_gravity(self): # Returns the gravity vector in the model 
        return self.gravity
    
    def get_n_external_forces(self):
        return len(self.get_external_forces_bodies()) * 3
    
    def get_external_forces_bodies(self):
        if getattr(self, "external_forces_bodies", None) is not None:
            return self.external_forces_bodies
        return list(set(cg["parent_body"] for cg in self.data["contact_geometries"] if cg.get("parent_body")))
    
    def get_n_internal_forces(self): # Returns the number of internal forces in the model (i.e. actuators)
        return len(self.data["forces"])
        
    def get_internal_forces(self): # Returns the list of internal forces (actuators) in the model
        return self.data["forces"]