# OpenSim (.osim) parser completeness

Status as of the 3D-modelling work adding `CustomJoint`/`UniversalJoint` support,
muscle-path polynomial fitting, and `Millard2012EquilibriumMuscle`. Verified
against `tests/models/rajogopal2016.osim` (Rajagopal et al. 2016, 22 bodies,
39 DOF, 80 muscles, 17 coordinate actuators).

## Supported

- **Bodies**: mass, COM, inertia (via the OpenSim API, `BodySet`).
- **Joints**: `PinJoint`, `PlanarJoint`, `WeldJoint`, `CustomJoint`, `UniversalJoint`.
  `CustomJoint`/`UniversalJoint` are decomposed into a sequence of axis-aligned
  hinge/slide elementary joints, one per independent coordinate (see
  `biosym/model/joints/joint_models/custom_joint.py`). Two known simplifications:
  - Nonlinear coupling functions on a coordinate's *secondary* transform axes
    (e.g. the knee's `SimmSpline`-based tibiofemoral rolling/gliding
    translation, coupled to the same `knee_angle` that already drives the
    primary rotation axis) are dropped; the joint reduces to a simple hinge
    about the primary axis. Anatomically small (~cm-scale) effect, not
    expected to matter for rigid-body dynamics validation.
  - A coordinate whose *only* driving function is nonlinear (e.g.
    `patellofemoral`'s `knee_angle_r_beta`, in reality driven by a
    `CoordinateCouplerConstraint` referencing the real knee angle -- see
    "Constraints" below) is still built as an independent hinge/slide DOF
    using that coordinate directly. Physically plausible but not coupled to
    anything else, since `CoordinateCouplerConstraint` isn't read.
- **Coordinates**: name, range (min/max), damping, stiffness. Armature is not
  read from OpenSim (no direct equivalent); always 0.0.
- **Markers**: via `getComponentList(osim.Marker)` / `MarkerSet`.
- **Contact geometries**: generic scrape of `ContactGeometrySet` (type +
  arbitrary parameters); not automatically turned into a biosym ground-contact
  model (`contact_parser.get_from_osim` does the translation for known force
  types, e.g. `HuntCrossleyForce`/`SmoothSphereHalfSpaceForce`, but most
  workflows instead layer a biosym-native `<ground_contact_model>` XML via the
  YAML `additional_parameters.ground_contact` mechanism -- see
  `biosym_projects/3d_simulations/models/rajogopal2016_drop.yaml` for an
  example).
- **Actuators**: `CoordinateActuator`, `TorqueActuator`. `optimal_force` is
  read and kept as the control-to-generalized-force scale (the actuator state is the control, bounded by
  `min_control`/`max_control`; the generalized force is control times `optimal_force`); `min_control`/`max_control` fall back to a nominal +/-1
  activation range when the source leaves them at OpenSim's own +/-infinity
  default (common, since many models rely on external tooling to set actual
  bounds). See `actuator_parser._control_bounds`.
- **Muscles**: `Millard2012EquilibriumMuscle`, `Thelen2003Muscle`, `DeGrooteFregly2016Muscle`. They require a fitted path
  (`requires_fitted_path`). A muscle whose model holds no path is fitted automatically (`fit_muscle_paths=None`, the
  default) and the fit is cached on disk; a path the model already contains is not fitted again. `fit_muscle_paths=False`
  never fits (the muscles that need a path are skipped), `True` refits all of them. `BiosymModel.fit_muscle_paths()` fits
  them after the model is defined. Fitting is expensive (see `../../../performance_bottlenecks.md`).

## Not supported

- **`ConstraintSet`** (e.g. `CoordinateCouplerConstraint`, present twice in
  `rajogopal2016.osim`, coupling the two patellae to their respective knee
  angles): never read. `biosym/constraints/` is unrelated (OCP transcription
  constraints, not OpenSim mechanical constraints). A model with a genuine
  (non-patella) coordinate coupler would silently get an extra, uncoupled DOF.
- **`WrapObjectSet` / `PathWrapSet`**: never read. Muscle-tendon length
  fitting (`OsimParser._fit_muscle_paths`) still uses OpenSim's own
  `Muscle.getLength()`/`computeMomentArm()` API, which DOES account for
  wrapping internally when computing those values -- so the *fitted lengths
  are wrap-correct*. What's missing is any geometric wrap-surface
  representation for biosym's own muscle-line *visualization*
  (`Millard2012.plot()` draws straight lines between the raw `PathPointSet`
  points, ignoring wrap surfaces -- a cosmetic gap only).
- **`ControllerSet`**: never read (irrelevant to biosym's collocation/forward-
  simulation use, where controls are optimization variables or explicit
  inputs, not OpenSim controllers).
- **Muscle types other than `Millard2012EquilibriumMuscle`** (`Thelen2003Muscle`,
  `DeGrooteFregly2016Muscle`, etc.): silently skipped by `actuator_parser`
  (unregistered type -> printed skip message). Would need their own OSIM
  reader + curve implementation; likely low-value given `Millard2012EquilibriumMuscle`
  is by far OpenSim's most common muscle class in modern models.
- **Non-Muscle `PathActuator`s** (plain point-to-point/via-point actuators
  without muscle dynamics): not distinguished from muscles by the parser;
  would fall through as an unregistered force type today.
- **`Frame`-only bodies / massless intermediate frames** used purely for
  geometry (not `Body`s): `OsimParser` requires mass+COM+inertia to build a
  body entry (`osim_parser.py` Pass 1) and silently skips anything missing
  those.

## Known simplifications in the new muscle-path fitting

- **Additive/separable multi-DOF length model**: a muscle crossing several
  coordinates gets one polynomial fit *per coordinate independently* (all
  other coordinates held at their default value during that sweep), and the
  total length is the sum of contributions. This is the same assumption used
  by regression-based muscle models (e.g. the BioMAC-Sim-Toolbox gait2d
  muscle set biosym's `Hill2d` model was ported from) but is an approximation
  for muscles whose length depends non-separably on combinations of joint
  angles (e.g. strong hip-flexion/hip-rotation interaction for some hip
  muscles).
- **Moment arm is the analytic derivative of the fitted length polynomial**,
  not independently fit -- guarantees length/moment-arm consistency but means
  moment-arm accuracy is bounded by the length polynomial's fit quality
  (`degree=3` default, `n_samples=9` default, both configurable via
  `OsimParser._fit_muscle_paths` kwargs).
- **Crossed-coordinate detection** uses `computeMomentArm` at the model's
  *default* pose only. A muscle with a moment arm that's exactly zero at the
  default pose but nonzero elsewhere (uncommon, but possible for some complex
  paths) would be missed and treated as not crossing that coordinate.
