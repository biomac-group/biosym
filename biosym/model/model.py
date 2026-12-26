"""
BiosymModel: Core biomechanical modeling functionality.

This module provides the main BiosymModel class for creating, manipulating,
and simulating biomechanical models from various input formats (XML, OSIM, YAML).
The module handles model parsing, symbolic equation generation, JAX compilation,
and provides interfaces for optimal control problems.
"""

import os
import time
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional

_cachedir = os.path.expanduser("~/.biosym/jax_cache")
_model_cache = os.path.expanduser("~/.biosym/")
os.environ["JAX_COMPILATION_CACHE_DIR"] = _cachedir  # This needs to happen before importing jax
os.environ["jax_persistent_cache_min_compile_time_secs".upper()] = "0.01"
os.makedirs((_cachedir), exist_ok=True)

import contextlib
import hashlib
from functools import partial

import cloudpickle
import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pandas as pd
import yaml
from sympy import Matrix, lambdify, symbols

from biosym.utils import useful_functions as uf
from sympy.physics.mechanics import (
    Inertia,
    KanesMethod,
    Point,
    ReferenceFrame,
    RigidBody,
    dynamicsymbols,
)

from biosym.model.joints import *
from biosym.model.joints.joint_models import *
from biosym.model.actuators import *
from biosym.model.actuators.actuator_models import *
from biosym.model.contact import *
from biosym.model.contact.contact_geometries import *
from biosym.model.contact.contact_models import *
from biosym.model.parsers import *
from biosym.model.parsers.base_parser import BaseParser
from biosym.utils import states as states_module
from biosym.utils import rnea, aba

if TYPE_CHECKING:
    from biosym.model.parsers.base_parser import BaseParser


class _ModelProperties(NamedTuple):
    names: list[str]
    symbols: list
    n: int

    def __str__(self) -> str:
        return f"Properties Field: {self.names}\nNumber of items: {self.n}\nSymbols: {self.symbols}"

    def __repr__(self) -> str:
        return self.__str__()


class _ForceProperties(NamedTuple):
    names: list[str]
    symbols: list
    n: int
    passive_idx: jnp.ndarray
    active_idx: jnp.ndarray
    combined_idx: jnp.ndarray

    def __str__(self) -> str:
        return f"Force Properties: {self.names}\nNumber of items: {self.n}\nSymbols: {self.symbols}\nPassive indices: {self.passive_idx}\nActive indices: {self.active_idx}\nCombined indices: {self.combined_idx}"

    def __repr__(self) -> str:
        return self.__str__()


def is_dof_joint(joint) -> bool:
    """Does this flat joint own a degree of freedom?

    Two kinds of joint carry topology without owning a coordinate:
      * welds -- zero axis, zero range, no motion at all;
      * driven joints -- they move, but as a function of another coordinate (a
        CoordinateCouplerConstraint, a CustomJoint's secondary transform axis, or
        a locked coordinate held at a constant).

    Anything indexing a per-coordinate array by joint must filter with *this*
    predicate. Actuators are the reason it is a shared function rather than a
    repeated comprehension: a muscle's moment-arm matrix has one column per
    joint, and those columns must line up with `model.coordinates`. When the two
    filters disagree the mismatch surfaces far away, as a broadcasting error deep
    inside a muscle model.
    """
    return joint.get("type") != "weld" and not joint.get("driven_by")


# Entries of `BiosymModel.run` that come from the symbolic forward kinematics.
_FK_RUN_KEYS = frozenset({
    "FK", "FK_vis", "FK_marker", "FK_dot", "FK_ddot",
    "FK_uncompiled", "FK_vis_uncompiled", "FK_marker_uncompiled", "FK_dot_uncompiled", "FK_ddot_uncompiled",
})


class _LazyRun(dict):
    """
    ``BiosymModel.run`` that builds the symbolic forward kinematics on the first read of one of its entries.

    The symbolic FK is about 95 % of the model build time (about 100 s for the SIPP model) and only
    the constraints and objectives on body positions, the marker tracking and the result plots read it.
    Reading means ``run[key]``, ``key in run`` and ``run.get(key)``; writing never triggers the build.
    """

    def __init__(self, model, *args):
        super().__init__(*args)
        self._model = model

    def _build(self, key):
        if key in _FK_RUN_KEYS and not self._model._fk_built:
            self._model._build_fk()

    def __getitem__(self, key):
        self._build(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self._build(key)
        return super().__contains__(key)

    def get(self, key, default=None):
        self._build(key)
        return super().get(key, default)


class BiosymModel:
    """Biomechanical model class for biosym.

    This class provides functionality to load, save, and manipulate biomechanical
    models from various formats. It handles symbolic mechanics, JAX compilation,
    and provides interfaces for optimization and simulation.
    """

    _fk_built = True        # False on a model whose symbolic forward kinematics is still to be built (see _LazyRun)

    # Extra slack added outside each coordinate's anatomical range, in degrees.
    # 0 for prediction problems, where the .osim range is the real limit. Raise
    # it for tracking, where measured data can sit slightly outside a nominal
    # range and a hard bound would make the NLP infeasible.
    coordinate_margin_deg = 15.0

    def __init__(
        self,
        definition_file: str,
        get_hash: bool = False,
        compile_eom: bool = False,
        fit_muscle_paths: bool | None = None,
        muscle_paths: dict | None = None,
    ) -> None:
        """Initialize a BiosymModel from a definition file.

        Parameters
        ----------
        definition_file : str
            Path to model definition file (.xml, .osim, or .yaml)
        get_hash : bool, optional
            If True, only compute model hash without full initialization, by default False
        compile_eom : bool, optional
            If True, compile symbolic equations of motion and JAX functions, by default False
        fit_muscle_paths : bool or None, optional
            OSIM models only. Fit muscle-tendon-length-vs-joint-angle
            polynomials, which the OpenSim muscles (Millard2012, Thelen2003,
            DeGroote2016) need to build with real, geometry-derived moment arms.
            ``None`` (default): fit the path of a muscle whose muscle model
            requires one and whose model definition holds none (neither given in
            ``muscle_paths`` nor cached from an earlier fit); do not fit muscles
            that need no path, nor those that already have one. Muscles of a
            ``muscle_model: gait3d`` override are not fitted here: their path is
            the polynomial in the gait3d muscle data file, which is itself made
            by a fit of the .osim (`gait3d_muscle_data`) and cached. ``True``
            refits every muscle that requires a path. ``False`` fits nothing, so
            muscles needing a path are skipped; call `fit_muscle_paths` later.
            The fit calls into the OpenSim API once per joint angle sample per
            crossed coordinate per muscle, which is expensive for models with
            wrapping surfaces (several minutes for ~90 muscles); fits are cached
            on disk, and ``load_model`` caches the built model.
        muscle_paths : dict or None, optional
            Fits the model definition already contains, ``{muscle_name: fit}``
            (the ``muscle_paths`` attribute of a built model).

        Raises
        ------
        ValueError
            If definition_file format is not supported
        NotImplementedError
            If trying to load not yet supported files
        """
        definition_file = os.path.abspath(os.path.expanduser(definition_file))
        self.compile_eom = compile_eom
        self.muscle_paths = {}
        self.definition_file_yaml = None
        self.cfg = None
        cfg = None
        if definition_file.endswith(".yaml"):
            self.definition_file_yaml = definition_file
            # Load the yaml file and check for the model name
            with open(definition_file) as f:
                cfg = yaml.safe_load(f)
            self.cfg = cfg
            # Replace the definition file with the model name
            definition_file = os.path.join(os.path.dirname(definition_file), cfg["model"]["name"])
        self.definition_file = definition_file
        # parser-level settings of the model yaml (set before anything is parsed)
        actuator_parser.configure_from_cfg(cfg, self.definition_file_yaml)
        osim_parser.OsimParser.configure_from_cfg(cfg)
        # Set whenever the model is ultimately backed by an OpenSim file --
        # directly (.osim) or via a .yaml wrapper whose "model.name" points at
        # one (definition_file is resolved to that base file above). None for
        # MuJoCo-XML-based models. biosym.results.opensim_viewer uses
        # this to load a matching osim.Model for playback, so it can only be
        # used with OpenSim-based models.
        self.osim_file = definition_file if definition_file.endswith(".osim") else None

        if definition_file.endswith(".xml"):
            parser = mujoco_parser.MujocoParser(definition_file)
            if parser.has_actuators():
                self.actuators = actuator_parser.get_from_xml(
                    parser.get_actuators(),
                    joints=parser.get_joints(),
                    joint_names=[j["name"] for j in parser.get_joints() if is_dof_joint(j)],
                )
                parser.actuators = self.actuators.get_actuators()
            if parser.has_contact_model():
                self.gc_model = contact_parser.get_from_xml(parser.get_contact_model())
                parser.external_forces_bodies = self.gc_model.get_bodies()

        # Parsing the OpenSim models
        elif definition_file.endswith(".osim"):
            parser = osim_parser.OsimParser(
                definition_file, fit_muscle_paths=False if get_hash else fit_muscle_paths, muscle_paths=muscle_paths)
            # Translate OpenSim to Biosym standard
            self._translate_osim_to_biosym(parser)
            self.muscle_paths = parser.muscle_paths

        else:
            raise ValueError("Model definition file must be in .xml, .osim, or .yaml format.")

        # Check for additional parameters if there is a .yaml file
        if cfg is not None:
            if "additional_parameters" in cfg["model"]:
                if "ground_contact" in cfg["model"]["additional_parameters"]:
                    gc_model_file = os.path.join(
                        os.path.dirname(definition_file),
                        cfg["model"]["additional_parameters"]["ground_contact"]["file"],
                    )
                    self.gc_model = contact_parser.get_from_xml(gc_model_file)
                    if cfg["model"]["additional_parameters"]["ground_contact"]["replace_existing"] == True:
                        parser.external_forces_bodies = self.gc_model.get_bodies()
                    else:
                        raise NotImplementedError(
                            "Adding ground contact to existing models is not implemented yet. Try replacing them instead."
                        )
                if "actuators" in cfg["model"]["additional_parameters"]:
                    actuators_cfg = cfg["model"]["additional_parameters"]["actuators"]
                    if "file" in actuators_cfg:
                        actuator_model_file = os.path.join(os.path.dirname(definition_file), actuators_cfg["file"])
                        self.actuators = actuator_parser.get_from_xml(
                            actuator_model_file,
                            joints=parser.get_joints(),
                            joint_names=[j["name"] for j in parser.get_joints() if is_dof_joint(j)],
                        )
                        if actuators_cfg["replace_existing"] == True:
                            parser.actuators = self.actuators.get_actuators()
                        else:
                            raise NotImplementedError(
                                "Adding actuators to existing models is not implemented yet. Try replacing them instead."
                            )
                    # A "scale" block rescales whichever CoordinateActuator(s) are
                    # already present (freshly loaded above, or already built from
                    # the base model/OSIM translation) -- it does not require "file".
                    if "scale" in actuators_cfg:
                        self._apply_actuator_scale_overrides(actuators_cfg["scale"])
                    # Opt-in analytic Jacobian of the Millard/Thelen muscle torque. A
                    # class-level switch read when the forward pass is traced, so it
                    # applies to every muscle model built afterwards in this process.
                    if "fast_torque_jacobian" in actuators_cfg:
                        from biosym.model.actuators.actuator_models import millard2012

                        millard2012.Millard2012.fast_torque_jacobian = bool(actuators_cfg["fast_torque_jacobian"])
                if "visuals" in cfg["model"]["additional_parameters"]:
                    # meshes and muscle lines for the viewer of a model that has no .osim (`viewer3d.load_model_visuals`);
                    # only the path is kept, so the cached model stays small
                    self.visuals_file = os.path.join(
                        os.path.dirname(definition_file), cfg["model"]["additional_parameters"]["visuals"]["file"])
                if "joints" in cfg["model"]["additional_parameters"]:
                    # Two schemas share this block. Global defaults (jointK2, jointD,
                    # exclude) are applied after _create_dictionaries() builds the
                    # joints list; per-joint passive parameters (damping, range-limit
                    # spring, in-range spring, ...) are written into the flat joint
                    # dicts before PassiveTorques is built. See _apply_joint_overrides.
                    joints_cfg = cfg["model"]["additional_parameters"]["joints"] or {}
                    reserved = ("jointK2", "jointD", "exclude")
                    self._joint_limit_cfg = {k: v for k, v in joints_cfg.items() if k in reserved}
                    self._apply_joint_overrides(
                        parser, {k: v for k, v in joints_cfg.items() if k not in reserved})

        self.run = {}
        self._create_dictionaries(parser)
        if get_hash:
            return
        self._create_sympy_model()
        self._set_default_values()
        self.positions = list(self.body_origins.keys())
        self._fk_built = False
        self.run = _LazyRun(self, self.run)

        # Future work, tbd: (These should be disabled or enabled by a flag in the config file); so that we don't need to compile everything every time
        if hasattr(self, "gc_model"):
            g_mag = float(np.abs(self.default_constants.g).max())
            self.gc_model.process_eom(self, body_weight=self.reference_body_weight())  # If the GC model needs to add extra equations of motion, it will do so here (body_weight is in Newtons, i.e. mass * g)
            self._register_contact_model(self.gc_model)
        if hasattr(self, "actuators"):
            self.actuators.process_eom(self)
        self._register_actuator_model(getattr(self, "actuators", None))

        if self.compile_eom:
            self._create_eom()
            self._create_jax_eom()

        self._create_variable_dataframe()

        # ABA fails on bodies with zero inertia components (e.g. thin toe bodies); Kane path unaffected
        self._register_aba_rnea()

        if not self.compile_eom:
            # compile_eom=False skips the SymPy/Kane symbolic derivation entirely
            # (its compile time explodes for larger 3D non-planar models -- see
            # performance_bottlenecks.md), so model.run["mass_matrix"]/["forcing"]
            # would otherwise not exist at all. Provide them via RNEA instead, so
            # any code written against that interface (the OCP `dynamics`
            # constraint, SimulationEnvironment's "sympy" backend) works
            # transparently for compile_eom=False models too.
            self._register_rnea_mass_matrix_forcing()

        # self._create_FK(parser)
        # self._create_IMU(parser) ....

    def fit_muscle_paths(self, muscles: list[str] | None = None, force: bool = False) -> list[str]:
        """Fit muscle paths after the model is defined and rebuild the model with them, in place.

        Only muscles whose muscle model requires a fitted path are touched
        (``requires_fitted_path``); a muscle of a ``muscle_model: gait3d``
        override is not, its path is in the gait3d muscle data file. The fits
        are cached on disk, so the next ``BiosymModel``/``load_model`` of the
        same file finds them. The model is re-initialised with the fits, which
        recomputes constants, states, bounds and the run functions (the
        ``model.run`` entries are new objects afterwards).

        Parameters
        ----------
        muscles : list of str, optional
            Names of the muscles to fit. Default: every muscle that needs a path
            and has none.
        force : bool, optional
            Refit muscles that already have a path. By default they are kept.

        Returns
        -------
            Names of the muscles whose path was fitted.
        """
        from biosym.model.actuators.actuator_parser import muscle_needs_fitted_path, muscle_path_fit_needed
        from biosym.model.parsers import osim_parser as _osim_parser

        if self.osim_file is None:
            raise ValueError("fit_muscle_paths needs a model that is backed by an OpenSim (.osim) file.")
        actuator_parser.configure_from_cfg(self.cfg, self.definition_file_yaml)    # the muscle model is module level
        parser = _osim_parser.OsimParser(self.osim_file, fit_muscle_paths=False, muscle_paths=self.muscle_paths)
        muscle_forces = {f["name"]: f for f in parser.data["forces"] if f.get("type") and f.get("name")}
        if muscles is not None:
            unknown = [m for m in muscles if m not in muscle_forces]
            if unknown:
                raise ValueError(f"fit_muscle_paths: unknown muscles {unknown}.")
        names = list(muscle_forces) if muscles is None else list(muscles)
        todo = []
        for name in names:
            f = muscle_forces[name]
            requires = muscle_needs_fitted_path(f["type"])
            if force:
                f["parameters"].pop("_fitted_path", None)
            if muscle_path_fit_needed(requires, f):
                todo.append(name)
        if not todo:
            return []
        fits = parser._fit_muscle_paths(only=set(todo))
        parser.muscle_paths = {**self.muscle_paths, **fits}
        parser._write_path_cache({n: parser.muscle_paths[n] for n in todo if n in parser.muscle_paths})
        args = self.definition_file_yaml or self.osim_file
        compile_eom = self.compile_eom
        self.__dict__.clear()
        self.__init__(args, compile_eom=compile_eom, fit_muscle_paths=False, muscle_paths=parser.muscle_paths)
        return todo

    def _translate_osim_to_biosym(self, parser):
        """Translates raw OpenSim parser output into the Biosym architecture."""

        _JOINT_BUILDERS = {
            "PinJoint":       pin_joint.PinJoint,
            "PlanarJoint":    planar_joint.PlanarJoint,
            "WeldJoint":      weld_joint.WeldJoint,
            "CustomJoint":    custom_joint.CustomJoint,
            "UniversalJoint": universal_joint.UniversalJoint,
            # NOTE: register any newly implemented joint type here.
            }

        # Translate bodies
        # Shift body origins to joint center, since the body origins in OpenSim models are not placed at the joints
        for body in parser.get_bodies():
            parser.convert_body_frame(body)

        # Translate Joints
        # Flatten the OSIM joints for consistency with the biosym pipeline and replace parser.data["joints"]
        new_joints = []
        for joint in parser.get_joints():
            joint_type = joint.get("type")
            builder = _JOINT_BUILDERS.get(joint_type)
            if builder is None:
                raise NotImplementedError(
                    f"Joint '{joint.get('name')}' of type '{joint_type}' is not yet "
                    f"supported by the translator. Register it in _JOINT_BUILDERS."
                )
            new_joints.extend(builder(joint).flat_joints)
        parser.data["joints"] = new_joints

        # Weld joints have zero DOF, so they must not become coordinates. The
        # kinematic tree does not need them: a body's parent and its offset are
        # carried on the body itself, so dropping the weld still places the
        # child rigidly at the right transform. Keeping them would add a
        # coordinate that appears nowhere in the equations of motion, leaving
        # the mass matrix singular.
        welded = [j["name"] for j in new_joints if j["type"] == "weld"]
        new_joints = [j for j in new_joints if j["type"] != "weld"]
        parser.data["joints"] = new_joints

        # Also update each body's nested joint list to the flattened joints,
        # since _create_sympy_model's frame-builder reads body["joints"]. Without
        # this, bodies keep their original PlanarJoint/WeldJoint/PinJoint entries
        # and the frame-builder finds no hinges/slides.
        for body in parser.data["bodies"]:
            body["joints"] = [j for j in new_joints if j["child"] == body["name"]]
        if welded:
            print(f"Weld joints removed from the DOF list (rigid, 0 DOF): {welded}")

        # Translate Internal Forces (Actuators, Muscles, etc.)
        if parser.get_n_internal_forces() > 0:
            # Actuator models index their moment-arm/path matrices by joint, and
            # those columns have to line up with model.coordinates -- so this must
            # use exactly the DOF filter the coordinates themselves are built with.
            actuators = actuator_parser.get_from_osim(
                parser.data["forces"],
                parser.data["joints"],
                joint_names=[j["name"] for j in parser.get_joints() if is_dof_joint(j)],
            )
            if actuators is not None:
                self.actuators = actuators
            else:
                print("No actuators found in the OpenSim force set "
                      "(only contact or other non-actuator forces present).")

        # Translate External Forces (Contact Geometries + Forces)
        # Build the contact model from the parsed OSIM contact geometries and
        # force set. This mirrors what the MuJoCo path does with 
        # get_from_xml: produce a gc_model object, then tell the
        # parser which bodies receive external forces so _create_dictionaries
        # sizes the force/torque slots.
        if parser.get_n_external_forces() > 0:
            gc_model = contact_parser.get_from_osim(parser.data["contact_geometries"], parser.data["forces"],)
            if gc_model is not None:
                self.gc_model = gc_model
                parser.external_forces_bodies = gc_model.get_bodies()

        print("Successfully translated OpenSim model to Biosym standard.")

    # Keys a yaml wrapper may set per joint under
    # model.additional_parameters.joints. Anything else is rejected, so a typo
    # fails loudly instead of silently doing nothing.
    _JOINT_OVERRIDE_KEYS = ("damping", "stiffness", "spring_stiffness", "spring_ref",
                            "exp_moment", "exp_width",
                            "exp_moment_lower", "exp_moment_upper",
                            "exp_width_lower", "exp_width_upper",
                            "exp_angle_lower", "exp_angle_upper",
                            "limit_quadratic", "passive_lower", "passive_upper",)

    def _apply_joint_overrides(self, parser, joints_cfg):
        """Write per-joint passive parameters from a yaml wrapper into the joints.

        Works for any source format (.osim or .xml), since it edits the flat
        joint dicts that every parser produces, before PassiveTorques is built.
        Opt-in: a wrapper without a `joints` block changes nothing.

        Example wrapper (Models/mouse_20dof.yaml):

            model:
              name: mouse_20dof.osim
              additional_parameters:
                joints:
                  knee_r_rz:
                    spring_stiffness: 5.0e-4     # N.m/rad, acts everywhere
                    spring_ref: -1.5708          # rad, neutral angle
                    damping: 5.0e-6              # N.m.s/rad

        Joint names are biosym's flat joint names, i.e. the coordinate names
        without the "q_" prefix. Values are in SI units and radians, in this
        model's own angle convention.
        """
        if not joints_cfg:
            return
        joints = parser.get_joints()
        by_name = {j["name"]: j for j in joints}
        for name, params in joints_cfg.items():
            key = name[2:] if name.startswith("q_") else name
            if key not in by_name:
                raise ValueError(
                    f"additional_parameters.joints: unknown joint '{name}'. "
                    f"Available: {list(by_name)}")
            params = params or {}
            bad = [k for k in params if k not in self._JOINT_OVERRIDE_KEYS]
            if bad:
                raise ValueError(
                    f"additional_parameters.joints.{name}: unknown keys {bad}. "
                    f"Allowed: {list(self._JOINT_OVERRIDE_KEYS)}")
            joint = by_name[key]
            for k, v in params.items():
                joint[k] = float(v)
        print(f"additional_parameters.joints: passive parameters set on "
              f"{len(joints_cfg)} joint(s)")

    def _create_dictionaries(self, parser: "BaseParser") -> None:
        """Create dictionaries for model components.

        Creates dictionaries for coordinates, speeds, accelerations, forces,
        joints, bodies, and external forces. Each contains list of names,
        start_index in the state vector, and number of items.

        Parameters
        ----------
        parser : BaseParser
            Model parser instance containing parsed model data

        Notes
        -----
        This data is needed to build the state vector correctly and index on it.

        Todo
        ----
        - Treat constrained joints - they actually change the number of DOFs
        - Add muscles, they have a different number of states than torques
        - Mujoco: allow assignment of less bodies for external forces
        """
        all_sites = parser.get_sites()
        markers = [s for s in all_sites if not s.get("name").startswith("vis_")]
        sites = [s for s in all_sites if s.get("name").startswith("vis_")]

        self.dicts = {
            "bodies": parser.get_bodies(),
            "joints": parser.get_joints(),
            "sites": sites,  # keep only torso as a site
            "markers": markers,  # all other xml sites become markers
        }

        # {coordinate: {"coordinate": driver, "scale": a, "offset": b}} for every
        # coordinate a CoordinateCouplerConstraint drives, i.e. q = a*q_driver + b.
        # Empty for models without such constraints. These joints still move; they
        # are just not degrees of freedom. Consulted by the ABA backend, whose
        # recursion assumes one independent DOF per joint.
        self.driven_coordinates = dict(getattr(parser, "data", {}).get("driven_coordinates", {}))
        # {coordinate: value} for every coordinate the source model locks. Held
        # constant rather than imported as a DOF -- see
        # OsimParser._eliminate_locked_coordinates.
        self.locked_coordinates = dict(getattr(parser, "data", {}).get("locked_coordinates", {}))

        # Create overviews of all states.
        # Two kinds of joint carry topology but are not degrees of freedom, and must
        # not become coordinates -- otherwise each adds a phantom decision variable:
        #   * welds: zero axis, zero range, no motion at all;
        #   * driven joints: they do move, but as a function of another coordinate
        #     (a CoordinateCouplerConstraint), so their value is determined, not free.
        #   * locked joints: pinned at a constant value by the source model.
        dof_joints = [j for j in parser.get_joints() if is_dof_joint(j)]

        # Every joint model has to copy `driven_by` from its coordinate onto the
        # flat joints it emits, and one that forgets simply hands back a free DOF --
        # silently, and only for the joint types that model covers. Check the
        # outcome instead of trusting each implementation: the parser knows exactly
        # which coordinates must not be free.
        should_not_be_free = set(self.driven_coordinates) | set(self.locked_coordinates)
        leaked = sorted(
            j["name"] for j in dof_joints if j["name"] in should_not_be_free
        )
        if leaked:
            raise RuntimeError(
                f"Coordinates {leaked} are locked or coupler-driven in the source "
                "model but became degrees of freedom. The joint model that built "
                "them is not propagating 'driven_by' from its coordinates."
            )

        n_dof = len(dof_joints)
        self.coordinates = _ModelProperties(
            names=[f"q_{joint['name']}" for joint in dof_joints],
            symbols=Matrix(symbols([f"q_{joint['name']}" for joint in dof_joints])),
            n=n_dof,
        )
        self.speeds = _ModelProperties(
            names=[f"qd_{joint['name']}" for joint in dof_joints],
            symbols=Matrix(symbols([f"qd_{joint['name']}" for joint in dof_joints])),
            n=n_dof,
        )
        self.accs = _ModelProperties(
            names=[f"qdd_{joint['name']}" for joint in dof_joints],
            symbols=Matrix(symbols([f"qdd_{joint['name']}" for joint in dof_joints])),
            n=n_dof,
        )
        # Passive actuators need to be defined here. Welds are excluded for the
        # same reason as above: forward() returns one torque per DOF, so it has
        # to be built on the same joint list the coordinates were.
        self._apply_joint_limit_defaults()
        self.passive_actuators = passive_torques.PassiveTorques(dof_joints)
        passive_actuated_joints = self.passive_actuators.get_actuated_joints()

        # Gaurding against no-active-actuator case
        if hasattr(self, "actuators"):
            active_actuated_joints = list(self.actuators.get_actuated_joints())
        else:
            active_actuated_joints = []
        
        # Indices into tau are positions in the vector of degrees of freedom, so count over the
        # DOF joints only: self.dicts["joints"] also holds the driven and locked joints (the
        # coupled knee axes, the wrists), which would shift every index behind them.
        all_joints = [joint["name"] for joint in dof_joints]
        actuated_joints = [j for j in dict.fromkeys(active_actuated_joints + passive_actuated_joints) if j in all_joints]
        self.tau = _ForceProperties(
            names=[f"t_{joint}" for joint in all_joints if joint in actuated_joints],
            n=len(actuated_joints),
            symbols=Matrix(symbols([f"tau_{joint}" for joint in all_joints if joint in actuated_joints])),
            passive_idx=jnp.array([i for i, j in enumerate(all_joints) if j in passive_actuated_joints], dtype=jnp.int32),
            active_idx=jnp.array([i for i, j in enumerate(all_joints) if j in active_actuated_joints], dtype=jnp.int32),
            combined_idx=jnp.array([i for i, j in enumerate(all_joints) if j in actuated_joints], dtype=jnp.int32),
        )
        # The first representation of external forces is a list of bodies, where the forces can be applied
        n_ext_forces = parser.get_n_external_forces()
        self.ext_forces = _ModelProperties(
            names=[f"f_{force}_{dim}" for force in parser.get_external_forces_bodies() for dim in ["x", "y", "z"]],
            symbols=Matrix(
                symbols(
                    [f"f_{force}_{dim}" for force in parser.get_external_forces_bodies() for dim in ["x", "y", "z"]]
                )
            ),
            n=n_ext_forces,
        )

        # And torques
        self.ext_torques = _ModelProperties(
            names=[f"m_{force}_{dim}" for force in parser.get_external_forces_bodies() for dim in ["x", "y", "z"]],
            symbols=Matrix(
                symbols(
                    [f"m_{force}_{dim}" for force in parser.get_external_forces_bodies() for dim in ["x", "y", "z"]]
                )
            ),
            n=n_ext_forces,
        )

        # Sites and markers are fixed relative to parent body frame -> NOT part of state vector

        n_sites = len(sites)
        self.sites_parsed = {
            "base_names": [f"site_{s['name']}" for s in sites],
            "n_sites": n_sites,
        }

        n_markers = len(markers)
        self.markers_parsed = {
            "base_names": [f"marker_{m['name']}" for m in markers],
            "n_markers": n_markers,
        }

        self.state_vector = (
            self.coordinates.names
            + self.speeds.names
            + self.accs.names
            + self.tau.names
            + self.ext_forces.names
            + self.ext_torques.names
        )
        self.n_states = len(self.state_vector)

        # Create dictionaries for all constants
        i = len(self.state_vector)
        self.g = _ModelProperties(
            names=["g_x", "g_y", "g_z"],
            symbols=Matrix(symbols(["g_x", "g_y", "g_z"])),
            n=3,
        )
        i += 3

        self.mass = _ModelProperties(
            names=[f"m_{body['name']}" for body in parser.get_bodies()],
            symbols=Matrix(symbols([f"m_{body['name']}" for body in parser.get_bodies()])),
            n=len(parser.get_bodies()),
        )
        i += len(parser.get_bodies())

        inertia_tensor = ["Ixx", "Ixy", "Ixz", "Iyy", "Iyz", "Izz"]
        self.inertia = _ModelProperties(
            names=[f"I_{body['name']}_{dim}" for body in parser.get_bodies() for dim in inertia_tensor],
            symbols=Matrix(
                symbols([f"I_{body['name']}_{dim}" for body in parser.get_bodies() for dim in inertia_tensor])
            ),
            n=len(parser.get_bodies()) * len(inertia_tensor),
        )
        i += len(parser.get_bodies()) * len(inertia_tensor)

        self.com = _ModelProperties(
            names=[f"com_{body['name']}_{dim}" for body in parser.get_bodies() for dim in ["x", "y", "z"]],
            symbols=Matrix(
                symbols([f"com_{body['name']}_{dim}" for body in parser.get_bodies() for dim in ["x", "y", "z"]])
            ),
            n=len(parser.get_bodies()) * 3,
        )
        i += len(parser.get_bodies()) * 3

        self.offset = _ModelProperties(
            names=[f"offset_{body['name']}_{dim}" for body in parser.get_bodies() for dim in ["x", "y", "z"]],
            symbols=Matrix(
                symbols([f"offset_{body['name']}_{dim}" for body in parser.get_bodies() for dim in ["x", "y", "z"]])
            ),
            n=len(parser.get_bodies()) * 3,
        )
        i += len(parser.get_bodies()) * 3

        self.constants = self.g.names + self.mass.names + self.inertia.names + self.com.names + self.offset.names
        self.n_constants = len(self.constants)

        self.gravity = parser.get_gravity()

        # Initialize default states and constants
        self.default_states = states_module.States(
            q=np.zeros(self.coordinates.n),
            qd=np.zeros(self.speeds.n),
            qdd=np.zeros(self.accs.n),
            tau=np.zeros(self.tau.n),
            ext_forces=np.zeros(self.ext_forces.n),
            ext_torques=np.zeros(self.ext_torques.n),
        )
        self.default_constants = states_module.Constants(
            g=self.gravity,
            mass=np.zeros(self.mass.n),
            inertia=np.zeros(self.inertia.n),
            com=np.zeros(self.com.n),
            offset=np.zeros(self.offset.n),
        )

        self._symbols = Matrix(
            [
                p.symbols
                for p in [
                    self.coordinates,
                    self.speeds,
                    self.accs,
                    self.tau,
                    self.ext_forces,
                    self.ext_torques,
                    self.g,
                    self.mass,
                    self.inertia,
                    self.com,
                    self.offset,
                ]
            ]
        )

    def _set_default_values(self) -> None:
        """Create default values for the model.

        These are used to initialize the model and can be changed later.
        Sets gravity, masses, and other body parameters to their default values.
        """

        def concat_defaults(value: str) -> np.ndarray:
            """Concatenate all default values for the bodies."""
            if value == "g":
                return np.array(self.gravity)
            all_values = []
            for body in self.dicts["bodies"]:
                all_values.append(body[value])
            # return a
            return np.array(all_values).flatten()

        # Get all values that are stored as lists
        default_constants_dict = {}
        for _value_dict, value in zip(
            [self.g, self.mass, self.com, self.offset, self.inertia], ["g", "mass", "com", "body_offset", "inertia"]
        ):
            default_constants_dict[value if value != "body_offset" else "offset"] = concat_defaults(value)

        self.default_constants = self.default_constants.replace(**default_constants_dict)

    def _create_sympy_model(self) -> None:
        """Create the symbolic equations of motion (EOM) for the model.

        Creates symbolic representations using SymPy for coordinates, speeds,
        and forces. Every value is stored in the vector self._v for vectorization.
        Sets up reference frames, bodies, and mechanical constraints.
        """
        self._nv = self.n_states + self.n_constants
        # We set everything with the IndexedBase, so that it is vectorized
        # However, coordinates and speeds need to be dynamicsymbols, therefore we create a separate vector for them and merge them later
        self._dynamic_q = Matrix(self.coordinates.n, 1, lambda i, _: dynamicsymbols(f"dyn_q{i}"))
        self._dynamic_qd = Matrix(self.speeds.n, 1, lambda i, _: dynamicsymbols(f"dyn_qd{i}"))

        len(self.dicts["bodies"])

        # Maybe the IndexedBase needs to be initialized with its data types
        # e.g. [self._v[i] for i in :self.n_states] = [dynamicsymbols(name) for name in self.state_vector]; [self._v[i] for i in self.n_states:] = [symbols(name) for name in self.constants]
        self.ground_frame = ReferenceFrame("ground")  # Fixed ground frame
        self.origin = Point("origin")
        self.origin.set_vel(self.ground_frame, 0)  # For treadmill models, we could just set a velocity here
        self.body_origins = {}
        self.rigid_bodies = {}
        self.reference_frames = {}
        self.mass_centers = {}
        self.loads = []
        # kinematic differential equations: d coordinates - speeds = 0
        self.kd_eqs = [
            *[x.diff() - y for x, y in zip(self._dynamic_q, self._dynamic_qd)],
        ]

        # Get the model topology (A tree-like to help navigating the model)
        # This might change the indexing order of the bodies --> needs to be tested
        # Use body_idx as a substitute for now to be safe
        self.topology_tree = self._create_topology_tree()

        def build_reference_frames(
            topology: list[dict[str, Any]],
            parent_frame: Optional[ReferenceFrame] = None,
            parent_origin: Optional[Point] = None,
        ) -> None:
            for idx, node in enumerate(topology):
                body_name = node["name"]
                body_idx = [body["name"] for body in self.dicts["bodies"]].index(body_name)
                children = node["children"]

                # Get the current body data
                body = next((b for b in self.dicts["bodies"] if b["name"] == body_name), None)

                parent_frame = self.ground_frame if parent_frame is None else parent_frame
                parent_origin = self.origin if parent_origin is None else parent_origin

                # The joint frame: the parent frame rotated by this body's fixed
                # joint orientation. OpenSim gives every joint a PhysicalOffsetFrame
                # on each side, each with its own rotation; the parser folds the
                # child-side rotation into this body's com/inertia/outgoing offsets
                # (OsimParser.convert_body_frame) and leaves the parent-side rotation
                # in body["body_orientation"] for us to apply here.
                #
                # Joint axes and slide directions are quantities *of the joint*, so
                # they live in this frame, not the parent body frame. The positional
                # offset stays in parent_frame -- OpenSim's parent_offset is measured
                # in the parent body.
                joint_frame = _oriented_frame(
                    f"{body_name}_joint_frame", parent_frame, body.get("body_orientation")
                )

                body_origin = Point(f"{body_name}_origin")
                joint_offset = _to_sympy_vector(
                    self.offset.symbols[3 * body_idx : 3 * (body_idx + 1)],
                    parent_frame,
                )
                joint_speed = 0
                # Slide joint logic
                n_hinges = 0
                for joint in body["joints"]:
                    if joint["type"] == "slide":
                        symbol, symbol_dot = self._joint_symbols(joint)
                        joint_offset += _to_sympy_vector(joint["axis"], joint_frame) * symbol
                        joint_speed += _to_sympy_vector(joint["axis"], joint_frame) * symbol_dot
                    elif joint["type"] == "hinge":
                        n_hinges += 1

                body_origin.set_pos(parent_origin, joint_offset)
                body_origin.set_vel(parent_frame, joint_speed)
                self.body_origins[body_name] = body_origin
                body_frame = ReferenceFrame(f"{body_name}_frame")

                intermediate_frames = [joint_frame]  # We use one frame per rotation
                # We may need to expose intermediate frames for adding joint torques to them
                idx_h = 0  # hidden iterator to only iterate over hinges
                hinge_idx = 0  # iterator for all jointss
                while hinge_idx < n_hinges:
                    joint = body["joints"][idx_h]
                    if joint["type"] == "hinge":
                        # Check if we need to add a new frame
                        symbol, symbol_dot = self._joint_symbols(joint)
                        joint_angle = _to_sympy_vector(joint["axis"], intermediate_frames[-1])
                        joint_angvel = _to_sympy_vector(joint["axis"], intermediate_frames[-1])
                        if hinge_idx == n_hinges - 1:
                            # I think that we need add the joints iteratively to the frame, order matters
                            body_frame.orient(intermediate_frames[-1], "Axis", (symbol, joint_angle))
                            body_frame.set_ang_vel(intermediate_frames[-1], joint_angvel * symbol_dot)
                        else:
                            new_frame = ReferenceFrame(f"{body_name}_{joint['name']}_frame_{hinge_idx}")
                            new_frame.orient(intermediate_frames[-1], "Axis", (symbol, joint_angle))
                            new_frame.set_ang_vel(intermediate_frames[-1], joint_angvel * symbol_dot)
                            intermediate_frames.append(new_frame)
                        hinge_idx += 1
                    idx_h += 1

                if n_hinges == 0:
                    # No rotational DOF (weld joint, or a body with only slides):
                    # the body's frame is fixed in orientation to its parent -- but
                    # fixed *at the joint frame*, not aligned with the parent. A weld
                    # off a rotated joint frame is exactly where this used to be
                    # silently wrong. Zero rotation relative to joint_frame keeps a
                    # defined angular-velocity path for v2pt_theory.
                    body_frame.orient(joint_frame, "Axis", (0, joint_frame.z))
                    body_frame.set_ang_vel(joint_frame, 0)
                
                self.reference_frames[body_name] = body_frame
                build_reference_frames(children, body_frame, body_origin)

        build_reference_frames(self.topology_tree)

        def build_bodies(topology: list[dict[str, Any]]) -> None:
            for _idx, node in enumerate(topology):
                body_name = node["name"]
                body_idx = [body["name"] for body in self.dicts["bodies"]].index(body_name)
                children = node["children"]
                body_origin = self.body_origins[body_name]
                body_frame = self.reference_frames[body_name]

                # Set pos and lin_vel for the body
                mass_center_point = Point(f"{body_name}_mass_center")
                com_pos = _to_sympy_vector(
                    self.com.symbols[3 * body_idx : 3 * (body_idx + 1)],
                    body_frame,
                )
                mass_center_point.set_pos(body_origin, com_pos)
                # The ground velocity of the mass centre is only needed by Kane's method (compile_eom). Setting it here
                # differentiates the whole chain above the body, which takes many minutes for deep trees (MS-Human-700's
                # hands sit 12 hinges below the pelvis); without compile_eom sympy derives it on demand, if ever asked.
                if self.compile_eom:
                    mass_center_point.v2pt_theory(body_origin, self.ground_frame, body_frame)
                self.mass_centers[body_name] = mass_center_point

                # set inertia tensor
                inertia_tensor = self.inertia.symbols[6 * body_idx : 6 * (body_idx + 1)]
                body_inertia = Inertia.from_inertia_scalars(mass_center_point, body_frame, *inertia_tensor)

                # Create the body
                body = RigidBody(
                    body_name,
                    mass_center_point,
                    body_frame,
                    self.mass.symbols[body_idx],
                    body_inertia,
                )
                self.rigid_bodies[body_name] = body

                build_bodies(children)

        build_bodies(self.topology_tree)

        # create site Points so vel/acc exist symbolically (fixed offset in parent frame)
        self.markers = {}
        markers_list = self.dicts.get("markers")
        for marker_ in markers_list:
            name = marker_.get("name")
            parent = marker_.get("parent")
            parent_frame = self.reference_frames[parent]
            parent_origin = self.body_origins[parent]
            marker_pt = Point(f"{name}_marker")
            # Use parser-provided local position (fixed in parent frame), otherwise zero
            local_pos = marker_.get("pos", [0.0, 0.0, 0.0])
            sym_vec = _to_sympy_vector(list(local_pos), parent_frame)
            marker_pt.set_pos(parent_origin, sym_vec)
            marker_pt.v2pt_theory(parent_origin, self.ground_frame, parent_frame)
            self.markers[name] = marker_pt

        self.sites = {}
        sites_list = self.dicts.get("sites")
        for site_ in sites_list:
            name = site_.get("name")
            parent = site_.get("parent")
            parent_frame = self.reference_frames[parent]
            parent_origin = self.body_origins[parent]
            site_pt = Point(f"{name}_site")
            # Use parser-provided local position (fixed in parent frame), otherwise zero
            local_pos = site_.get("pos", [0.0, 0.0, 0.0])
            sym_vec = _to_sympy_vector(list(local_pos), parent_frame)
            site_pt.set_pos(parent_origin, sym_vec)
            site_pt.v2pt_theory(parent_origin, self.ground_frame, parent_frame)
            self.sites[name] = site_pt

        # Add gravitational forces
        for _bodyname, rigid_body in self.rigid_bodies.items():
            gravity_f = rigid_body.mass * (
                self.ground_frame.x * self.g.symbols[0]
                + self.ground_frame.y * self.g.symbols[1]
                + self.ground_frame.z * self.g.symbols[2]
            )
            self.loads.append((rigid_body.masscenter, gravity_f))

        # Add internal forces
        for i, raw_joint_name in enumerate(self.tau.names):
            joint_name = "_".join(raw_joint_name.split("_")[1:])
            assert joint_name in [j["name"] for j in self.dicts["joints"]], (
                f"Joint {joint_name} not found in the model definition file, but has an actuator defined."
            )
            joint_idx = [j["name"] for j in self.dicts["joints"]].index(joint_name)
            axis = self.dicts["joints"][joint_idx]["axis"]
            parent_body = self.dicts["joints"][joint_idx]["parent"]
            child_body = self.dicts["joints"][joint_idx]["child"]

            parent_frame = self.reference_frames[parent_body] if parent_body != "ground_frame" else self.ground_frame
            child_frame = self.reference_frames[child_body]
            if self.dicts["joints"][joint_idx]["type"] != "hinge":
                raise NotImplementedError(
                    "Internal forces are only implemented for hinge joints. (Are you a hydraulic excavator or why do you need a slide joint?)"
                )
            force_vector = _to_sympy_vector(
                [self.tau.symbols[i] * axis[j] for j in range(3)],
                parent_frame if parent_frame is not None else self.ground_frame,
            )
            force_body = (child_frame, force_vector)
            force_parent_body = (parent_frame, -force_vector)
            self.loads.append(force_body)
            self.loads.append(force_parent_body)

        # Add external forces - double check if this is correct
        # We are using body.origin to apply the force, but it could also be applied to the mass center or an arbitrary point - that is tbd
        for idx, force in enumerate(self.ext_forces.names):
            # Only parse every 3rd entry, because they are x,y,z
            if idx % 3 != 0:
                continue
            body_name = "_".join(force.split("_")[1:-1])
            assert body_name in [body["name"] for body in self.dicts["bodies"]], (
                f"Body {body_name} not found in the model, but has an external force defined."
            )
            force_vector = _to_sympy_vector(self.ext_forces.symbols[idx : idx + 3], self.ground_frame)
            # print(f"Force vector: {force_vector} at {self.body_origins[body_name]}")
            force_body = (self.body_origins[body_name], force_vector)
            self.loads.append(force_body)

        # Add external torques - also double check if this is correct
        for idx, torque in enumerate(self.ext_torques.names):
            if idx % 3 != 0:
                continue
            body_name = "_".join(torque.split("_")[1:-1])
            torque_vector = _to_sympy_vector(self.ext_torques.symbols[idx : idx + 3], self.ground_frame)
            torque_body = (self.reference_frames[body_name], torque_vector)
            self.loads.append(torque_body)

        # Define separate SymPy vector symbols for decoupled JAX lambdification
        len(self.dicts["bodies"])

    def _create_topology_tree(self) -> list[dict[str, Any]]:
        """Create a tree-like topology structure.

        Creates a hierarchical tree structure based on the parent-child
        relationships of bodies defined in self.dicts['bodies'].

        Returns
        -------
        List[Dict[str, Any]]
            Tree structure with nested body relationships
        """
        # # First, create a dictionary mapping to quickly look up parent-child relationships
        # body_dict = {body['name']: body for body in self.dicts['bodies']}

        # Define a recursive function to build the tree structure
        def build_tree(parent_name: str) -> list[dict[str, Any]]:
            children = [body["name"] for body in self.dicts["bodies"] if body["parent"] == parent_name]
            # Build the current node
            tree = {
                "name": parent_name,
                "children": [build_tree(child) for child in children],
            }
            return tree

        # Build topology starting from the root nodes
        root_bodies = [body["name"] for body in self.dicts["bodies"] if body["parent"] == "ground_frame"]
        topology_tree = [build_tree(root) for root in root_bodies if root != "ground_frame"]  # Exclude ground_frame
        return topology_tree

    def _create_eom(self) -> None:
        """Create the equations of motion (EOM) for the model.

        Uses Kane's method to generate the symbolic equations of motion
        from the defined mechanical system. Stores results in the model
        for later compilation.
        """
        # Create the equations of motion using KanesMethod

        km = KanesMethod(
            self.ground_frame,
            q_ind=list(self._dynamic_q),
            u_ind=list(self._dynamic_qd),
            kd_eqs=self.kd_eqs,
        )
        self.fr, self.frstar = km.kanes_equations(list(self.rigid_bodies.values()), self.loads)
        self.kane = km
        self.eom = self.fr + self.frstar
        # replace the accelerations in the EOM with the v_ states
        print("Replacing dynamic symbols in the EOM with the v_ states, this might take a while...")
        self.eom = self._replace_dyn(self.eom)

    def _create_jax_eom(self) -> None:
        """Create JAX-compiled equations of motion.

        Converts the symbolic equations of motion to JAX-compatible functions
        for high-performance numerical computation. Includes automatic
        differentiation capabilities.
        """
        a = time.time()
        self.confun = lambdify(self._symbols, self.eom, modules="jax", cse=True, docstring_limit=2)

        self._precompile_fn(
            self.confun, (self.default_states, self.default_constants), "kane_jacobian", jacobian=True
        )

        self._precompile_fn(self.confun, (self.default_states, self.default_constants), "kane")


        mm_replaced = self._replace_dyn(self.kane.mass_matrix)
        self.mass_matrix = lambdify(
            self._symbols,
            mm_replaced,
            modules="jax",
            cse=True,
            docstring_limit=2,
        )
        self.run["mass_matrix_uncompiled"] = self.mass_matrix
        self._precompile_fn(self.mass_matrix, (self.default_states, self.default_constants), "mass_matrix")
        # NOTE: no "mass_matrix_jacobian" here. A brute-force jax.jacobian of the
        # full n x n mass matrix is never actually needed: the dynamics residual
        # (biosym/constraints/dynamics.py:confun_mm_tau) already has a custom_jvp
        # that differentiates the *contracted* M(q) @ qdd product directly (O(n)
        # per direction) instead of the full mass-matrix tensor (O(n^2) per
        # direction). This entry was unused anywhere in the codebase and only
        # added compile time/memory.


        forcing_replaced = self._replace_dyn(self.kane.forcing)
        self.forcing = lambdify(
            self._symbols,
            forcing_replaced,
            modules="jax",
            cse=True,
            docstring_limit=2,
        )
        self.run["forcing_uncompiled"] = self.forcing
        self._precompile_fn(self.forcing, (self.default_states, self.default_constants), "forcing")
        self._precompile_fn(self.forcing, (self.default_states, self.default_constants), "forcing_jacobian", jacobian=True)


    def _build_fk(self) -> None:
        """Build the symbolic forward kinematics now (called by `_LazyRun` on the first read of an FK entry)."""
        self._fk_built = True        # first: _create_fk writes into run, and a read of run must not recurse
        self._create_fk(True)

    def _create_fk(self, get_fk_dot: bool = True) -> None:
        """Create forward kinematics (FK) functions for the model.

        Creates symbolic and compiled functions for computing body positions
        and velocities in the global reference frame.

        Parameters
        ----------
        get_fk_dot : bool, optional
            Whether to also compute velocity kinematics, by default True

        Notes
        -----
        Currently returns positions of body_origins in the global frame.
        FK for markers etc. should be added in different functions for max speed.
        """
        self.positions = list(self.body_origins.keys())
        pos_vector = []
        pos_vector_markers = []
        for _, point in self.body_origins.items():
            pos_vector.append(
                [
                    point.pos_from(self.origin).dot(frame_dim)  # position of bidy origins in ground (global) frame
                    for frame_dim in [
                        self.ground_frame.x,
                        self.ground_frame.y,
                        self.ground_frame.z,
                    ]
                ]
            )
        pos_vector_ = Matrix(pos_vector)
        pos_vector_ = self._replace_dyn(pos_vector_)
        pos_vector_ = lambdify(self._symbols, pos_vector_, modules="jax", cse=True, docstring_limit=2)
        self.run["FK_uncompiled"] = pos_vector_
        pos_vector_ = self._precompile_fn(pos_vector_, (self.default_states, self.default_constants), "FK")

        # Visualization FK: gather markers (if any)
        if self.dicts.get("markers") is not None:
            for marker_pt in self.markers.values():
                pos_vector_markers.append(
                    [
                        marker_pt.pos_from(self.origin).dot(frame_dim)
                        for frame_dim in (self.ground_frame.x, self.ground_frame.y, self.ground_frame.z)
                    ]
                )

            pos_vector_marker_ = Matrix(pos_vector_markers)
            pos_vector_marker_ = self._replace_dyn(pos_vector_marker_)
            pos_vector_marker_ = lambdify(self._symbols, pos_vector_marker_, modules="jax", cse=True, docstring_limit=2)
            self.run["FK_marker_uncompiled"] = pos_vector_marker_
            # store compiled/jitted visualization function
            pos_vector_marker_ = self._precompile_fn(
                pos_vector_marker_, (self.default_states, self.default_constants), "FK_marker"
            )

        # Visualization FK: bodies + markers + sites (when available)
        pos_vector_sites: list[list] = []
        if self.dicts.get("sites") is not None:
            for site_pt in self.sites.values():
                pos_vector_sites.append(
                    [
                        site_pt.pos_from(self.origin).dot(frame_dim)
                        for frame_dim in (self.ground_frame.x, self.ground_frame.y, self.ground_frame.z)
                    ]
                )

        # Assemble visualization rows: start from bodies, then markers, then sites
        pos_vector_vis_rows = list(pos_vector)  # bodies
        if pos_vector_markers:
            pos_vector_vis_rows.extend(pos_vector_markers)
        if pos_vector_sites:
            pos_vector_vis_rows.extend(pos_vector_sites)

        if len(pos_vector_vis_rows) > len(pos_vector):
            pos_vector_vis = Matrix(pos_vector_vis_rows)
            pos_vector_vis = self._replace_dyn(pos_vector_vis)
            pos_vector_vis = lambdify(self._symbols, pos_vector_vis, modules="jax", cse=True, docstring_limit=2)
            self.run["FK_vis_uncompiled"] = pos_vector_vis
            # store compiled/jitted visualization function
            pos_vector_vis = self._precompile_fn(
                pos_vector_vis, (self.default_states, self.default_constants), "FK_vis"
            )
        else:
            # No additional rows beyond bodies; fall back to body-only FK
            self.run["FK_vis_uncompiled"] = self.run["FK_uncompiled"]
            self.run["FK_vis"] = self.run["FK"]

        if get_fk_dot:
            vel_vector = []
            for _, point in self.body_origins.items():
                vel_vector.append(
                    [
                        point.vel(self.ground_frame).dot(frame_dim)
                        for frame_dim in [
                            self.ground_frame.x,
                            self.ground_frame.y,
                            self.ground_frame.z,
                        ]
                    ]
                )
            vel_vector = Matrix(vel_vector)
            vel_vector = self._replace_dyn(vel_vector)
            vel_vector = lambdify(self._symbols, vel_vector, modules="jax", cse=True, docstring_limit=2)
            self.run["FK_dot_uncompiled"] = vel_vector
            vel_vector = self._precompile_fn(vel_vector, (self.default_states, self.default_constants), "FK_dot")

            acc_vector = []
            for _, point in self.body_origins.items():
                acc_vector.append(
                    [
                        point.acc(self.ground_frame).dot(frame_dim)
                        for frame_dim in [
                            self.ground_frame.x,
                            self.ground_frame.y,
                            self.ground_frame.z,
                        ]
                    ]
                )
            acc_vector = Matrix(acc_vector)
            acc_vector = self._replace_dyn(acc_vector)  # acc causes dq/dt
            acc_vector = lambdify(self._symbols, acc_vector, modules="jax", cse=True, docstring_limit=2)
            self.run["FK_ddot_uncompiled"] = acc_vector
            acc_vector = self._precompile_fn(
                acc_vector, (self.default_states, self.default_constants), "FK_ddot"
            )

    def _precompile_fn(
        self, function: Callable, _inputs: tuple[str], name: str, jacobian: bool = False, is_jax_fn: bool = False
    ) -> None:
        """Precompile a function using JAX's JIT for faster execution.

        Parameters
        ----------
        function : Callable
            The function to precompile
        inputs : List[str]
            Input specification for the function
        name : str
            Name for storing the compiled function
        jacobian : bool, optional
            Whether to also compile the Jacobian, by default False


        Notes
        -----
        Uses serialization/deserialization to avoid JAX caching issues.
        This approach doesn't seem slower than normal jax.jit.
        """

        def _jit_function_template(function_: Callable, jacobian:bool=False, is_jax_fn: bool = False) -> Callable:
            def wrapped(states: Any, constants: Any) -> Any:
                states = states.filter('model')
                constants = constants.filter('model')
                if not is_jax_fn:
                    f = lambda states, constants: function_(*states.flatten(), *constants.flatten())
                else:
                    f = function_
                
                if sum(states.shape()) > 1:
                    if not jacobian:
                        n_dims = 2
                        vmapable = lambda states_, constants_: f(states_, constants_)
                    else:
                        n_dims = 3
                        vmapable = lambda states_, constants_: jax.jacobian(f)(states_, constants_)
                    if len(states.shape()) > 2:
                        states_shape = states.shape
                        reshaped_states = states.reshape(-1, states_shape[-1])
                        res = jax.vmap(vmapable, in_axes=(0, None))(reshaped_states, constants)
                        res = res.reshape(*states_shape[:-1], *res.shape[-n_dims:])
                    else:
                        res = jax.vmap(vmapable, in_axes=(0, None))(states, constants)
                else:
                    if not jacobian:
                        res = f(states, constants)
                    else:
                        res = jax.jacobian(f)(states, constants)
                return res.squeeze()

            return jax.jit(wrapped)

        self.run[name] = _jit_function_template(function, jacobian=jacobian, is_jax_fn=is_jax_fn)

    def _replace_dyn(self, function: Callable, _replace_d_q: bool = False) -> Callable:
        """
        Replace the dynamicsymbols in the function with the corresponding v_ states.
        This is needed to get the correct output from the function.
        """
        # Highest derivative order first: xreplace matches structurally, so
        # substituting d/dt(q) would not touch d2/dt2(q) and it would survive into
        # lambdify as an unprintable Derivative.
        #
        # A second derivative of q reaches here whenever sympy has to obtain a
        # point's ground velocity by differentiating its position -- which happens
        # when one coordinate drives both a slide and a hinge on the same body, as
        # a CustomJoint with coupled translation axes does (Rajagopal2016's
        # patellofemoral and walker knee). d2q/dt2 is the acceleration state by
        # definition, so this is a substitution, not an approximation.
        function = function.xreplace(
            dict(zip(self._dynamic_q.diff().diff(), self.accs.symbols)))
        function = function.xreplace(dict(zip(self._dynamic_q.diff(), self.speeds.symbols)))
        function = function.xreplace(dict(zip(self._dynamic_qd.diff(), self.accs.symbols)))
        function = function.xreplace(dict(zip(self._dynamic_q, self.coordinates.symbols)))
        function = function.xreplace(dict(zip(self._dynamic_qd, self.speeds.symbols)))
        return function

    def _register_contact_model(self, contact_model: Any, _skip_export: bool = True) -> None:
        """Register the forward function of the contact model as a function in the run dictionary and precompile it."""
        self.default_states = self.default_states.replace(gc_model=np.zeros(contact_model.get_n_states()))
        self.default_constants = self.default_constants.replace(gc_model=np.zeros(contact_model.get_n_constants()))
        lambda_func = partial(contact_model.forward, model=self)
        self.run["gc_model_jacobian"] = jax.jit(jax.jacobian(lambda_func))
        self.run["gc_model"] = jax.jit(lambda_func)
        self.contact_model = contact_model

    def _apply_joint_limit_defaults(self) -> None:
        """Apply a YAML `additional_parameters.joints` block to the joints list::

            joints:
              jointK2: 5000   # limit-spring stiffness [Nm/rad]
              jointD: 2       # joint damping [Nms/rad]
              exclude: [pelvis_tx, ...]   # optional; defaults to the floating base

        These become each joint's `stiffness`/`damping`, which `PassiveTorques`
        turns into a one-sided spring outside the coordinate's range plus linear
        damping.

        This matters because the two model sources differ: MuJoCo XML carries
        per-joint `stiffness`/`damping` attributes that `mujoco_parser` reads
        directly (which is where the 2D gait models get their 5000 Nm/rad limits),
        whereas OpenSim keeps end-range behaviour in `CoordinateLimitForce`
        objects in the ForceSet -- which biosym does not parse, and which many
        models (Rajagopal2016 among them) do not define at all. Without this,
        an .osim-sourced model has *zero* passive end-range torque and nothing
        stops a joint hyperextending.

        Only joints that do not already specify a value are touched, so an
        explicit per-joint stiffness/damping from the source file always wins.
        """
        cfg = getattr(self, "_joint_limit_cfg", None)
        if not cfg:
            return

        stiffness = cfg.get("jointK2")
        damping = cfg.get("jointD")
        if stiffness is None and damping is None:
            return

        # The floating base has no anatomical end-range to spring against --
        # gait2d.xml likewise leaves pelvis_tx/ty/tilt at stiffness 0 while every
        # anatomical joint gets 5000.
        exclude = cfg.get("exclude")
        if exclude is None:
            exclude = [
                joint["name"] for joint in self.dicts["joints"]
                if str(joint.get("parent", "")).lower().startswith("ground")
            ]
        exclude = set(exclude)

        applied = []
        for joint in self.dicts["joints"]:
            # Driven joints are excluded for the same reason welds are: they own no
            # coordinate, so `PassiveTorques` (built from dof_joints) never actuates
            # them and a stiffness here would be dead weight at best. At worst it is
            # nonsense -- a CustomJoint's secondary *translation* axis would be given
            # a limit spring in Nm/rad against a range measured in radians.
            if (joint["name"] in exclude or joint.get("type") == "weld"
                    or joint.get("driven_by")):
                continue
            changed = False
            if stiffness is not None and not joint.get("stiffness", 0.0):
                joint["stiffness"] = float(stiffness)
                changed = True
            if damping is not None and not joint.get("damping", 0.0):
                joint["damping"] = float(damping)
                changed = True
            if changed:
                applied.append(joint["name"])

        # Report only joints this actually changed. A source file that already
        # specifies stiffness/damping (every MuJoCo model does) keeps its own values,
        # so the common case is that this block is a no-op and should say nothing.
        if applied:
            print(f"Joint limits: filled in jointK2={stiffness}, jointD={damping} on "
                  f"{len(applied)} joint(s) that had none: {sorted(applied)}")

    def _apply_actuator_scale_overrides(self, scale_cfg: dict) -> None:
        """Set the gain and the control bounds of CoordinateActuators per joint, from a YAML
        `additional_parameters.actuators.scale` mapping, e.g.::

            scale:
              default: 10          # u = 1 -> 10 Nm for every joint not listed below
              arm_flex_r: {scale: 10, max_activation: 5}   # u in [-5, 5] -> up to 50 Nm
              arm_flex_l: {scale: 10, max_activation: 5}

        Each entry is either a bare number (scale, with max_activation=1) or a
        {"scale": ..., "max_activation": ...} dict. The state of the actuator is the
        control u in +/- max_activation and its generalized force is scale * u
        (``optimal_force``, as in OpenSim). A "default" entry applies to every actuated
        joint not otherwise listed; joints with neither an explicit entry nor a
        "default" keep what the model file gave (see actuator_parser._control_bounds).
        """
        def _resolve(entry):
            if isinstance(entry, dict):
                return float(entry.get("scale", 1.0)), float(entry.get("max_activation", 1.0))
            return float(entry), 1.0

        default_entry = scale_cfg.get("default")
        candidates = (
            self.actuators.models if isinstance(self.actuators, multi_actuator.MultiActuator)
            else [self.actuators]
        )
        for actuator in candidates:
            if not isinstance(actuator, coordinate_actuator.CoordinateActuator):
                continue
            joint_names = [d["joint"] for d in actuator._defs]
            new_min = list(actuator.bounds["states"]["min"])
            new_max = list(actuator.bounds["states"]["max"])
            gain = list(actuator.optimal_force)
            for idx, jn in enumerate(joint_names):
                entry = scale_cfg.get(jn, default_entry)
                if entry is None:
                    continue
                scale, max_act = _resolve(entry)
                gain[idx] = scale
                new_min[idx] = -max_act
                new_max[idx] = max_act
            actuator.optimal_force = jnp.array(gain)
            actuator.bounds["states"]["min"] = jnp.array(new_min)
            actuator.bounds["states"]["max"] = jnp.array(new_max)

    def reference_body_weight(self) -> float:
        """Body weight [N] that normalises contact forces: the mass of all bodies times g."""
        g_mag = float(np.abs(self.default_constants.g).max())
        if g_mag <= 0:      # zero gravity: a reference scale is still needed, use standard gravity
            g_mag = 9.80665
        return float(sum(self.default_constants.mass)) * g_mag

    def _register_actuator_model(self, actuator_model: Any) -> None:
        n_states = actuator_model.get_n_states() if actuator_model is not None else 0
        n_consts = actuator_model.get_n_constants() if actuator_model is not None else 0
        self.default_states = self.default_states.replace(actuator_model=np.zeros(n_states))
        self.default_constants = self.default_constants.replace(actuator_model=np.zeros(n_consts))

        has_active = actuator_model is not None

        def lambda_func(states: Any, constants: Any, model: Any, states_prev: Any = None, h: Any = None) -> Any:
            passive = self.passive_actuators.forward(states, constants, model, states_prev=states_prev, h=h)
            if has_active:
                f = actuator_model.forward(states, constants, model, states_prev=states_prev, h=h) + passive
            else:
                f = passive
            # f is full-DOF; extract the actuated-joint slots for tau.
            return f[self.tau.combined_idx] if f.ndim == 1 else f[:, self.tau.combined_idx]

        self.actuator_model = actuator_model
        lambda_func = partial(lambda_func, model=self)
        self.run["actuator_model"] = jax.jit(lambda_func)
        self.run["actuator_model_jacobian"] = jax.jit(jax.jacobian(lambda_func))

    def _register_aba_rnea(self) -> None:
        """Precompile the ABA (Articulated Body Algorithm) and RNEA (Recursive Newton-Euler Algorithm) functions."""
        # The idea is to have aba and rnea inside the model's run dictionary
        rnea_fun = rnea.get_rnea_biosym(self)
        self._precompile_fn(rnea_fun, (self.default_states, self.default_constants), "rnea", is_jax_fn=True)
        self._precompile_fn(rnea_fun, (self.default_states, self.default_constants), "rnea_jacobian", jacobian=True, is_jax_fn=True)

        # Same recursion, but computing ground contact from its own first pass
        # instead of reading it out of states.ext_forces. Registered alongside
        # rather than replacing it: run["rnea"] keeps taking external forces as
        # an input, which is what the OpenSim inverse-dynamics comparisons and
        # any caller supplying prescribed loads rely on.
        # (An implicit contact model carries its forces as states, so there is nothing to fuse.)
        # Fusing needs the contact model's body kinematics (`_kin`); a custom model that reads its forces from its own
        # states and brings no kinematics of this kind stays on the separate path.
        if getattr(self, "gc_model", None) is not None and not getattr(self.gc_model, "implicit", False) \
                and getattr(self.gc_model, "_kin", None) is not None:
            rnea_contact_fun = rnea.get_rnea_biosym(self, fuse_contact=True)
            self._precompile_fn(
                rnea_contact_fun, (self.default_states, self.default_constants),
                "rnea_contact", is_jax_fn=True)

        # An implicit contact model's law rows (state - law) from the same first pass, returned next to the torques:
        # the dynamics constraint appends them to its per-node residual (see constraints.dynamics).
        if getattr(self, "gc_model", None) is not None and getattr(self.gc_model, "implicit", False) \
                and hasattr(self.gc_model, "law_rows"):
            # Registered as the plain jitted function, not through _precompile_fn: that wrapper filters the states to
            # the 'model' group, which drops the contact states the law rows need.
            self.run["rnea_law"] = rnea.get_rnea_biosym(self, law=True)

        # ABA's recursion assumes one independent DOF per joint, which a driven
        # joint breaks (its motion belongs to another coordinate), so ABA is
        # deliberately not registered for such models -- see
        # aba._reject_driven_joints. Building the model must still work:
        # only forward simulation via ABA is withheld, and the RNEA-backed
        # mass_matrix/forcing pair covers those models instead.
        if self.driven_joint_names:
            return

        aba_fun = aba.get_aba_biosym(self)
        self._precompile_fn(aba_fun, (self.default_states, self.default_constants), "aba", is_jax_fn=True)
        self._precompile_fn(aba_fun, (self.default_states, self.default_constants), "aba_jacobian", jacobian=True, is_jax_fn=True)

        # Contact-fused ABA, for forward simulation that would otherwise have to
        # evaluate the contact model separately and feed the forces back in.
        if getattr(self, "gc_model", None) is not None and not getattr(self.gc_model, "implicit", False) \
                and getattr(self.gc_model, "_kin", None) is not None:
            aba_contact_fun = aba.get_aba_biosym(self, fuse_contact=True)
            self._precompile_fn(
                aba_contact_fun, (self.default_states, self.default_constants),
                "aba_contact", is_jax_fn=True)

    def _register_rnea_mass_matrix_forcing(self) -> None:
        """Provide model.run["mass_matrix"]/["forcing"] via RNEA, as a drop-in
        replacement for the SymPy/Kane-derived versions built in _create_eom.

        RNEA computes tau_req = M(q) qdd + C(q,qd) + g(q) - J(q)^T f_ext in a
        single O(n) recursive pass (see aba.get_rnea_jax_model's docstring) --
        it never forms M or the bias term separately. Both can still be
        recovered from a handful of extra RNEA calls: bias(q,qd) = RNEA(q, qd,
        qdd=0), and mass-matrix column i = RNEA(q, 0, qdd=e_i) - RNEA(q, 0, 0)
        (qd=0 kills the Coriolis term, leaving pure gravity to cancel out).
        That's n+2 RNEA evaluations for an n-DOF model instead of a single
        symbolic expression -- but since it needs no symbolic derivation at
        model-build time at all, it sidesteps the SymPy/Kane compile-time
        explosion for large 3D models entirely (confirmed: rajogopal2016, 39
        DOF, has compile_eom=True still not finished building after 18+
        minutes, vs. ~7s for the RNEA-backed path). Benchmarked on the same
        model at ~0.7ms/call (~2x a single direct RNEA call, not the naively
        expected ~39x -- jax.vmap batches the per-column RNEA calls
        efficiently) -- cheap enough for repeated OCP-solver evaluation. See
        scratch/benchmark_rnea_vs_rnea_massmatrix.py.
        """
        rnea = self.run["rnea"]
        nq = self.accs.n
        combined_idx = self.tau.combined_idx

        def _full_tau(states):
            return jnp.zeros(nq, dtype=states.qd.dtype).at[combined_idx].set(states.tau)

        def mass_matrix(states, constants):
            zero_qd_states = states.replace(qd=jnp.zeros_like(states.qd), qdd=jnp.zeros(nq))
            g_only = rnea(zero_qd_states, constants)

            def mm_column(e_i):
                s = states.replace(qd=jnp.zeros_like(states.qd), qdd=e_i)
                return rnea(s, constants) - g_only

            return jax.vmap(mm_column)(jnp.eye(nq)).T

        def forcing(states, constants):
            bias = rnea(states.replace(qdd=jnp.zeros(nq)), constants)
            return _full_tau(states) - bias

        self.run["mass_matrix"] = jax.jit(mass_matrix)
        self.run["forcing"] = jax.jit(forcing)

    def _create_variable_dataframe(self) -> None:
        """Create a dataframe with all variables in the model."""
        # Scale the force/torque bounds to the model rather than hard-coding
        # human values. A 34 g mouse and a 70 kg human differ by 2000x in body
        # weight, and a contact-force variable bounded at +/-100 kN when its
        # true value is 0.1 N sits at one millionth of its range, which IPOPT
        # cannot condition. Body weight (N) and the longest segment (m) give
        # the natural force and torque scales.
        g_mag = float(np.abs(self.default_constants.g).max())
        body_weight = float(np.sum(self.default_constants.mass) * g_mag)
        char_length = float(np.max(np.abs(self.default_constants.offset).reshape(-1, 3).sum(axis=1)))
        if body_weight <= 0 or char_length <= 0:      # degenerate model
            body_weight, char_length = 1000.0, 1.0
        force_limit = 10.0 * body_weight              # peak GRF is well under 1 BW per limb
        torque_limit = 3.0 * body_weight * char_length
        moment_limit = 2.0 * body_weight * char_length

        df = pd.DataFrame(columns=["type", "name", "x0", "xmin", "xmax"])
        for name in self.state_vector:
            var_type = "state"
            xmin = -3.14  # -np.inf
            xmax = 3.14  # np.inf
            if name.startswith("q_"):
                # Read the min / max values from the joint limits
                j_names = [j["name"] for j in self.dicts["joints"]]
                idx = self.coordinates.names.index(name)
                curr_joint = self.dicts["joints"][j_names.index(name[2:])]
                margin = np.deg2rad(getattr(self, "coordinate_margin_deg", 0.0))
                xmin = curr_joint["range"][0] - margin
                xmax = curr_joint["range"][1] + margin
                x0 = self.default_states.q[idx]
            elif name.startswith("qd_"):
                idx = self.speeds.names.index(name)
                xmin = -30  # From Bio-Sim-Toolbox
                xmax = 30
                x0 = self.default_states.qd[idx]
            elif name.startswith("qdd_"):
                idx = self.accs.names.index(name)
                xmin = -300
                xmax = 300
                x0 = self.default_states.qdd[idx]
            elif name.startswith("f_"):
                idx = self.ext_forces.names.index(name)
                xmin, xmax = -force_limit, force_limit
                x0 = self.default_states.ext_forces[idx]
            elif name.startswith("m_"):
                idx = self.ext_torques.names.index(name)
                xmin, xmax = -moment_limit, moment_limit
                x0 = self.default_states.ext_torques[idx]
            elif name.startswith("t_"):
                idx = self.tau.names.index(name)
                xmin, xmax = -torque_limit, torque_limit
                x0 = self.default_states.tau[idx]

            df.loc[len(df)] = [var_type, name, x0, xmin, xmax]

        x0 = self.default_constants.flatten()
        for i, name in enumerate(self.constants):
            var_type = "constant"
            xmin = -np.inf
            xmax = np.inf
            df.loc[len(df)] = [var_type, name, x0[i], xmin, xmax]
        self.variables = df

    def _joint_symbols(self, joint):
        """(value, rate) symbols for a flat joint's motion.

        A free joint uses its own q/qd. A *driven* joint has no q of its own: a
        CoordinateCouplerConstraint makes it `scale * q_driver + offset`, so it is
        expressed in the driver's symbols and its rate is `scale * qd_driver`. The
        body therefore still moves -- it just contributes no decision variable, and
        Kane picks up its inertia through the driver's partial velocities.
        """
        driven = joint.get("driven_by")
        if not driven:
            q = self._dynamic_q[self.coordinates.names.index(f"q_{joint['name']}")]
            qd = self._dynamic_qd[self.speeds.names.index(f"qd_{joint['name']}")]
            return q, qd

        driver = driven["coordinate"]
        poly = driven.get("poly", [driven["offset"], driven["scale"]])
        if driver is None:
            # A locked coordinate: constant value, zero rate. No driver exists to
            # express it in, which is exactly what `None` records.
            return poly[0], 0
        q = self._dynamic_q[self.coordinates.names.index(f"q_{driver}")]
        qd = self._dynamic_qd[self.speeds.names.index(f"qd_{driver}")]

        # value = sum(c_k q^k), rate = d(value)/dq * qd by the chain rule. Kane
        # needs the rate to be the exact derivative of the value, or the partial
        # velocities no longer match the configuration and the generalized forces
        # come out wrong -- so both are built from the same coefficients.
        value = sum(c * q ** k for k, c in enumerate(poly))
        rate = sum(k * c * q ** (k - 1) for k, c in enumerate(poly) if k >= 1) * qd
        return value, rate

    @property
    def driven_joint_names(self):
        """Names of every joint that moves but owns no degree of freedom.

        A superset of `driven_coordinates`: besides coupler-driven coordinates it
        includes a CustomJoint's secondary transform axes, which are functions of
        an axis handled earlier in the same joint and never appear as OpenSim
        coordinates at all. Use this, not `driven_coordinates`, to decide whether
        a backend can handle the model.
        """
        return sorted(
            joint["name"]
            for body in self.dicts["bodies"]
            for joint in body.get("joints", [])
            if joint.get("driven_by")
        )

    @property
    def fk_body_names(self):
        """Body names in the order `run["FK"]` returns their positions.

        This is the pre-order depth-first traversal of the topology tree used to
        build `body_origins`, which is *not* the order of `dicts["bodies"]` (for
        Rajagopal2016 the patella sits at index 6 here but index 3 there). Zipping
        FK output against `dicts["bodies"]` therefore silently misattributes every
        position after the first divergence.
        """
        return list(self.body_origins.keys())

    @property
    def opt_states(self):
        """Template for the free/optimized state fields per node.

        Excludes qdd, tau, ext_forces, ext_torques: those are derived on the
        fly (finite-difference of qd; calc_forces) rather than being
        independent decision variables in the optimization vector x.
        """
        return self.default_states.replace(qdd=None, tau=None, ext_forces=None, ext_torques=None)

    def _get_hash(self) -> str:
        hasher = hashlib.sha256()

        # 1. Hash the names of state_vector and constants
        all_state_names = "".join(self.state_vector + self.constants)
        hasher.update(all_state_names.encode())

        # 2. Hash files if self.definition_file is set
        def_file = getattr(self, "definition_file_yaml", None) or getattr(self, "definition_file", None)
        if def_file and os.path.exists(def_file):
            with open(def_file, "rb") as f:
                hasher.update(f.read())

        # If we have the yaml def file, also hash the xml definition_file
        xml_file = getattr(self, "definition_file", None)
        if xml_file and xml_file != def_file and os.path.exists(xml_file):
            with open(xml_file, "rb") as f:
                hasher.update(f.read())

        # Hash other referenced files
        cfg = getattr(self, "cfg", None)
        if cfg is not None and def_file:
            model_dir = os.path.dirname(def_file)
            try:
                gc_file = cfg["model"]["additional_parameters"]["ground_contact"]["file"]
                gc_path = os.path.join(model_dir, gc_file)
                if os.path.exists(gc_path):
                    with open(gc_path, "rb") as f:
                        hasher.update(f.read())
            except KeyError:
                pass
            try:
                data_file = cfg["model"]["additional_parameters"]["actuators"]["muscle_data"]
                data_path = os.path.join(model_dir, data_file)
                if data_file != "auto" and os.path.exists(data_path):
                    with open(data_path, "rb") as f:
                        hasher.update(f.read())
            except KeyError:
                pass
            try:
                act_file = cfg["model"]["additional_parameters"]["actuators"]["file"]
                act_path = os.path.join(model_dir, act_file)
                if os.path.exists(act_path):
                    with open(act_path, "rb") as f:
                        hasher.update(f.read())
            except KeyError:
                pass

        # 3. Hash all python files in the biosym package to invalidate cache on any code change
        try:
            package_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            py_files = []
            for root, _, files in os.walk(package_dir):
                for file in files:
                    if file.endswith(".py"):
                        py_files.append(os.path.join(root, file))
            # Sort to make hashing deterministic
            py_files.sort()
            for py_file in py_files:
                with open(py_file, "rb") as f:
                    hasher.update(f.read())
        except Exception:
            pass

        return hasher.hexdigest()

    def __getstate__(self):
        state = self.__dict__.copy()
        # Keep only SymPy functions/symbols and configuration but not JAX JIT compiled functions in self.run
        # We clear the compiled JAX functions to avoid serializing brittle hardware-specific tracer objects.
        safe_run = {}
        for k, v in state.get("run", {}).items():
            if k not in [
                "FK",
                "FK_marker",
                "FK_vis",
                "FK_ddot",
                "FK_dot",
                "jacobian",
                "confun",
                "mass_matrix",
                "forcing",
                "gc_model",
                "gc_model_jacobian",
                "actuator_model",
                "actuator_model_jacobian",
            ]:
                safe_run[k] = v
        state["run"] = safe_run
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Re-precompile/re-jit all dynamic JAX functions upon unpickling to ensure fresh JAX session tracers.
        self.run = getattr(self, "run", {})

        # 1. FK functions
        if "FK_uncompiled" in self.run:
            self._precompile_fn(self.run["FK_uncompiled"], (self.default_states, self.default_constants), "FK")
        if "FK_marker_uncompiled" in self.run:
            self._precompile_fn(self.run["FK_marker_uncompiled"], (self.default_states, self.default_constants), "FK_marker")
        if "FK_vis_uncompiled" in self.run:
            self._precompile_fn(self.run["FK_vis_uncompiled"], (self.default_states, self.default_constants), "FK_vis")
        elif "FK" in self.run:
            self.run["FK_vis"] = self.run["FK"]
        if "FK_dot_uncompiled" in self.run:
            self._precompile_fn(self.run["FK_dot_uncompiled"], (self.default_states, self.default_constants), "FK_dot")
        if "FK_ddot_uncompiled" in self.run:
            self._precompile_fn(self.run["FK_ddot_uncompiled"], (self.default_states, self.default_constants), "FK_ddot")
        if not self._fk_built:
            self.run = _LazyRun(self, self.run)      # after the lines above: their reads of `run` must not build the FK

        # 2. Dynamics JAX functions
        if hasattr(self, "confun"):
            self._precompile_fn(self.confun, (self.default_states, self.default_constants), "jacobian", jacobian=True)
            self._precompile_fn(self.confun, (self.default_states, self.default_constants), "confun")
        if "mass_matrix_uncompiled" in self.run:
            self._precompile_fn(self.run["mass_matrix_uncompiled"], (self.default_states, self.default_constants), "mass_matrix")
        if "forcing_uncompiled" in self.run:
            self._precompile_fn(self.run["forcing_uncompiled"], (self.default_states, self.default_constants), "forcing")

        # 3. Ground contact and actuator models
        if hasattr(self, "gc_model"):
            self._register_contact_model(self.gc_model)
        self._register_actuator_model(getattr(self, "actuators", None))


def _slice(dictionary: dict[str, Any]) -> slice:
    """
    Slice the state vector according to the dictionary
    To make accesing states / v_ easier.
    """
    return np.arange(dictionary["idx"], dictionary["idx"] + dictionary["n"])


def _oriented_frame(name: str, parent_frame: ReferenceFrame, orientation) -> ReferenceFrame:
    """A frame fixed in `parent_frame`, rotated by body-fixed XYZ Euler `orientation`.

    Returns `parent_frame` itself when the rotation is absent or zero, so models
    without joint-frame rotations (every MuJoCo-sourced model, and the many OpenSim
    joints whose frames are axis-aligned) build exactly the symbolic expressions
    they did before -- no extra frames, no change in generated code.

    The rotation is baked in as numbers rather than symbols: joint frames are fixed
    model geometry, never optimised, so making them symbolic would grow the constant
    vector and every Jacobian for no benefit.
    """
    if orientation is None:
        return parent_frame
    angles = np.asarray(orientation, dtype=float).reshape(-1)
    if angles.size != 3 or not np.any(angles):
        return parent_frame

    frame = ReferenceFrame(name)
    # rotation_matrix_xyz maps joint-frame vectors into the parent frame, i.e. it is
    # parent.dcm(joint) -- which is exactly what SymPy's "DCM" orientation expects.
    frame.orient(parent_frame, "DCM", Matrix(uf.rotation_matrix_xyz(angles)))
    frame.set_ang_vel(parent_frame, 0)
    return frame


def _to_sympy_vector(values: list[Any], reference_frame: ReferenceFrame) -> Any:
    """
    Convert a list of positional or directional values to a sympy.physics.mechanics.Vector.

    Args:
        values (list or tuple): A list or tuple containing [x, y, z] values.
        reference_frame (ReferenceFrame): The reference frame to use for the vector conversion.

    Returns
    -------
        Vector: A sympy Vector representation of the input values.
    """
    if len(values) != 3:
        raise ValueError("The input values must be a list or tuple of length 3.")
    return values[0] * reference_frame.x + values[1] * reference_frame.y + values[2] * reference_frame.z


# Bumped whenever a change to model construction makes older cached models wrong (v2: tau indices in DOF space).
_MODEL_CACHE_VERSION = 3


def load_model(
    model_file: str,
    force_rebuild: bool = False,
    compile_eom: bool = False,
    fit_muscle_paths: bool | None = None,
) -> "BiosymModel":
    """Load a model from a file with caching support.

    Parameters
    ----------
    model_file : str
        Path to model file (.xml, .osim, or .yaml format)
    force_rebuild : bool, optional
        If True, rebuild model even if cached version exists, by default False
    compile_eom : bool, optional
        If True, compile symbolic equations of motion and JAX functions, by default False
    fit_muscle_paths : bool or None, optional
        OSIM models only. ``None`` (default) fits the path of every muscle that
        needs one and has none yet, when the model is not in the cache yet (see
        BiosymModel.__init__ -- this is expensive, several minutes for a model
        with ~90 muscles; the fits are cached too); ``True`` refits every muscle
        that needs a path; ``False`` fits none and skips the muscles that need
        a path (``BiosymModel.fit_muscle_paths`` fits them afterwards). The whole built model (including
        the fitted polynomials) is cloudpickled to the cache below, so that
        cost is only ever paid once per model file; subsequent load_model calls
        with the same flags load the already-fitted model from the cache.

    Returns
    -------
    BiosymModel
        Loaded model instance

    Notes
    -----
    Uses hash-based caching to avoid recompiling identical models. The cache
    filename also encodes compile_eom/fit_muscle_paths (not just the file-content
    hash from BiosymModel._get_hash(), which is agnostic to these flags), so
    switching either flag for the same model file can never silently return a
    cached model built with the other flag's value. It also holds the JAX
    version, because the pickled functions contain code of the JAX release
    that built them.
    """
    model_file = os.path.abspath(os.path.expanduser(model_file))

    disable_cache = os.environ.get("BIOSYM_DISABLE_CACHE", "0").lower() in ("1", "true", "yes")
    force_rebuild_env = os.environ.get("BIOSYM_FORCE_REBUILD", "0").lower() in ("1", "true", "yes")
    force_rebuild = force_rebuild or force_rebuild_env

    if disable_cache:
        print("Caching is disabled via BIOSYM_DISABLE_CACHE. Compiling model from source...")
        return BiosymModel(model_file, compile_eom=compile_eom, fit_muscle_paths=fit_muscle_paths)

    # Generate a hash of the config / or xml tree and save the cloudpickled model in the cache
    model_hash = BiosymModel(model_file, get_hash=True, compile_eom=compile_eom)._get_hash()

    cache_dir = os.environ.get("BIOSYM_CACHE_DIR", _model_cache)
    os.makedirs(cache_dir, exist_ok=True)
    precision_tag = "x64" if bool(jax.config.read("jax_enable_x64")) else "x32"
    eom_tag = "eom" if compile_eom else "noeom"
    muscle_tag = {None: "musclefitauto", True: "musclefit", False: "nomusclefit"}[
        None if fit_muscle_paths is None else bool(fit_muscle_paths)]
    cache_path = os.path.join(cache_dir, f"{model_hash}_{precision_tag}_{eom_tag}_{muscle_tag}_jax{jax.__version__}_v{_MODEL_CACHE_VERSION}.cpkl")

    if not force_rebuild and os.path.exists(cache_path):
        print(f"Loading model from cache: {os.path.basename(cache_path)}")
        try:
            with open(cache_path, "rb") as f:
                model = cloudpickle.load(f)
            return model
        except Exception as e:
            print(f"Failed to load cached model ({e}). Rebuilding from source...")
            with contextlib.suppress(Exception):
                os.remove(cache_path)

    model = BiosymModel(model_file, compile_eom=compile_eom, fit_muscle_paths=fit_muscle_paths)
    # Save the model to the cache
    try:
        with open(cache_path, "wb") as f:
            cloudpickle.dump(model, f)
    except Exception as e:
        print(f"Warning: Failed to save model to cache ({e}).")
    return model


def clear_caches() -> None:
    """Clear the caches for JAX and the model.

    Removes all cached compiled functions and model files to force
    recompilation on next use. Useful for development and debugging.
    """
    # Clear the JAX cache
    print("Clearing the JAX cache...")
    if os.path.exists(_cachedir):
        for file in os.listdir(_cachedir):
            os.remove(os.path.join(_cachedir, file))
    print("Done.")
    # Clear the model cache
    assert (
        input("Are you sure you want to clear the model cache? This deletes all compiled sympy models (y/n)") == "y"
    ), "You need to confirm the deletion of the model cache."
    if os.path.exists(_model_cache):
        for file in os.listdir(_model_cache):
            if file.endswith(".cpkl"):
                os.remove(os.path.join(_model_cache, file))
    print("Done.")


# Small testing script
if __name__ == "__main__":
    import time

    from biosym.utils import states as states_module

    start = time.time()
    # model_file = "tests/models/pendulum.xml"
    model_file = "tests/models/gait2d/gait2d.yaml"
    # model_file = "tests/models/gait2d_torque/gait2d_torque.yaml"

    model = load_model(model_file, True)
    print(f"Reloading model in {time.time() - start} seconds")
    start = time.time()
    states = model.default_states
    constants = model.default_constants
    print(states)
    model.run["actuator_model"](states, constants)
    states_dict = states_module.concatenate([model.default_states] * 100)
    model.run["actuator_model"](states_dict, constants)

    for _ in range(1):
        model.run["jacobian"](states, constants)
    print(f"1 jacobian in in {time.time() - start} seconds (with reimporting)")
    print(model.run["jacobian"](states, constants))
    start = time.time()
    import timeit

    a = timeit.timeit(lambda: model.run["jacobian"](states, constants), number=10000)
    print(f"jacobian runs in {a / 10000} seconds")

    start = time.time()
    for _ in range(1):
        model.run["confun"](states, constants)
    print(f"1 confun in in {time.time() - start} seconds (with reimporting)")
    start = time.time()
    import timeit

    a = np.ones(model._nv)
    a = timeit.timeit(lambda: model.run["confun"](states, constants), number=10000)
    print(f"confun runs in {a / 10000} seconds")

    model.run["gc_model"](states, constants)
    a = timeit.timeit(lambda: model.run["gc_model"](states, constants), number=10000)
    print(f"gc_model runs in {a / 10000} seconds")

    a = timeit.timeit(lambda: model.run["gc_model_jacobian"](states, constants), number=10000)
    print(f"gc_model jacobian runs in {a / 10000} seconds")

    print("confun shape:", model.run["confun"](states, constants).shape)
    print("jacobian shape:", model.run["jacobian"](states, constants).model.shape)
    print("gc_model shape:", model.run["gc_model"](states, constants)[1].shape)
    print(
        "gc_model jacobian shape:",
        model.run["gc_model_jacobian"](states, constants)[0].model.shape,
    )
    