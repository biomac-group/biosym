"""Full-scale validation of biosym's OpenSim translation on real gait models.

The synthetic models in `tests/opensim_models.py` each isolate one convention.
This checks them all at once on complete models, for both kinematics (FK body
positions) and dynamics (generalized forces vs OpenSim's InverseDynamicsSolver):

* **Rajagopal2016** -- 22 bodies, coupler constraints, walker knees, a
  patellofemoral joint, 8 locked coordinates. The model the 3D work runs on, and
  the one whose joint-frame bug started all of this.
* **gait3d_pelvis213** -- BioMAC-Sim-Toolbox's 3D gait model. Every one of its 20
  joints is a CustomJoint, 28 axes are SimmSplines, 4 coordinates are locked. It
  is an independent check in two senses: a model biosym had never seen, and one
  whose Autolev source (`gait3d_pelvis213_FK.al`) states the intended conventions
  outright -- a 2-1-3 pelvis sequence, 3-1-2 hips, and `MotionVariables' q{33}''`,
  which is exactly the 33 degrees of freedom biosym must derive from 37
  coordinates minus 4 locked.

Two things this test does that an ad-hoc comparison script gets wrong, and which
are the whole reason it exists as a test:

* **It pins the pose down on both sides.** Rajagopal has a
  `CoordinateCouplerConstraint`, so `Model.assemble` is free to move coordinates
  to satisfy it. Feed it only the independent coordinates and it will quietly
  shift the pose -- and every body then differs from biosym for a reason that has
  nothing to do with biosym. The driven coordinates are therefore set explicitly
  from the same affine map biosym uses, and the pose is *read back and asserted*
  after assembly. An assembly-tolerance warning can no longer masquerade as a
  kinematics error.

* **It samples inside each coordinate's own range.** Rajagopal's knee range is
  [0, 120] degrees; a symmetric +-1.2 rad sample drives it far past its limit,
  where the tibiofemoral splines are extrapolated and assembly struggles. Errors
  measured there say nothing about the model in its working range.

The zero pose is exact to machine precision. Random poses carry the residual of
the polynomial fits standing in for the walker knee's and patellofemoral joint's
`SimmSpline` axis coupling (see `opensim_utils.fit_polynomial`) -- tens of
microns, and `SPLINE_TOLERANCE` is that residual rather than slack.
"""

import os

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)

opensim = pytest.importorskip("opensim")

from biosym.model import model as model_module
from tests import opensim_models as om_models

# Every SimmSpline axis is fitted with a polynomial anchored at the model's
# default pose, so the zero pose is exact by construction -- measured 3.5e-16 m.
EXACT_TOLERANCE = 1e-6      # metres

# Away from it, bodies below a spline-coupled joint carry the fit residual.
# Measured worst case over the full clinical range (knee to ~120 degrees) is
# 4.4e-5 m, on the patella. This bound sits just above that: tightening it is a
# real improvement, loosening it is a regression.
SPLINE_TOLERANCE = 1e-4     # metres

# How far OpenSim's assembler may leave a coordinate from the value it was given
# before the comparison is treated as invalid. Set by its own convergence: the
# constrained knee lands ~1e-9 rad out. Anything at this scale moves a body by
# well under a nanometre, so it cannot account for any error asserted below --
# while a genuine pose shift (a clamp, a lock, a constraint being solved) is
# orders of magnitude larger and still caught.
POSE_TOLERANCE = 1e-7            # radians / metres

_HERE = os.path.dirname(os.path.abspath(__file__))

# Bodies with no spline-coupled joint above them: they have no approximation to
# hide behind and must match OpenSim exactly at any pose. This is what catches a
# wrong rotation convention or a mirrored axis -- Rajagopal's `hip_l` drives its
# adduction and rotation through LinearFunction(-1, 0), and reading that as +1
# reverses the whole left hip while staying invisible at the zero pose.
RIGID_CHAIN = {
    "rajagopal2016": (
        "pelvis", "torso", "humerus_r", "humerus_l", "ulna_r", "ulna_l",
        "radius_r", "radius_l", "hand_r", "hand_l", "femur_r", "femur_l",
    ),
    # gait3d couples only the knees (quartic tibial translations), so everything
    # except tibia and below is exact.
    "gait3d_pelvis213": (
        "pelvis", "torso", "femur_r", "femur_l",
        "humerus_r", "humerus_l", "ulna_r", "ulna_l",
        "radius_r", "radius_l", "hand_r", "hand_l",
    ),
}

MODELS = {
    # Rajagopal2016 lives outside the repo, so it skips when absent.
    "rajagopal2016": os.path.normpath(os.path.join(
        _HERE, "..", "..", "biosym_projects", "3d_simulations", "models",
        "rajogopal2016.osim")),
    # BioMAC-Sim-Toolbox's 3D gait model, vendored from
    # BioMAC-Sim-Toolbox/src/model/gait3d/osim_files/gait3d_pelvis213.osim.
    # All 20 joints are CustomJoints, 28 axes are SimmSplines and 4 coordinates
    # are locked, so it exercises the whole CustomJoint translation path.
    "gait3d_pelvis213": os.path.join(_HERE, "models", "gait3d_pelvis213.osim"),
}


@pytest.fixture(scope="module", params=sorted(MODELS))
def real_model(request):
    name = request.param
    path = MODELS[name]
    if not os.path.exists(path):
        pytest.skip(f"{name} model not available at {path}")
    # Muscle paths are irrelevant to kinematics and cost ~9 s to fit.
    # These tests compare with OpenSim to 1e-6 m, so the splines use the "anchored" fit (up to degree 7, exact at the default
    # pose). The default "toolbox" fit (degree-4 polyfit as in the BioMAC-Sim-Toolbox) is 0.9 mm off by construction.
    from biosym.model.parsers import osim_parser
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(osim_parser.OsimParser, "configure_from_cfg",
                      classmethod(lambda cls, cfg: setattr(cls, "transform_fit", "anchored")))
        model = model_module.BiosymModel(path, compile_eom=False, fit_muscle_paths=False)
    return name, model, path


def _coordinate_ranges(osim_path):
    om = opensim.Model(osim_path)
    om.initSystem()
    cs = om.getCoordinateSet()
    return {cs.get(i).getName(): (cs.get(i).getRangeMin(), cs.get(i).getRangeMax())
            for i in range(cs.getSize())}


def _sample_pose(model, ranges, seed):
    """A random pose inside every coordinate's own range.

    Sampled at 25-75% of each range so no coordinate sits on a limit, where
    OpenSim's assembler has no freedom and clamping muddies the comparison.
    """
    rng = np.random.default_rng(seed)
    q = np.zeros(model.coordinates.n)
    for i, name in enumerate(model.coordinates.names):
        coordinate = name[2:]
        lo, hi = ranges[coordinate]
        lo, hi = max(lo, -3.0), min(hi, 3.0)
        q[i] = lo + (0.25 + 0.5 * rng.random()) * (hi - lo)
    return q


def _opensim_positions(model, osim_path, q):
    """Body positions from OpenSim at exactly the pose `q` describes.

    Raises if assembly moved the pose: that would make the comparison meaningless
    rather than merely inaccurate.
    """
    values = om_models.coord_map(model, q)
    for dep, spec in model.driven_coordinates.items():
        values[dep] = spec["scale"] * values[spec["coordinate"]] + spec["offset"]

    om = opensim.Model(osim_path)
    # Unclamp before building the system: Rajagopal's knee range starts at exactly
    # 0, so at the zero pose the assembler pushes it ~1e-5 rad off its own limit to
    # satisfy the clamp -- enough to shift distal bodies by several microns and to
    # look like a small, mysterious biosym error. Clamping is a solver aid with no
    # place in a kinematics comparison at a prescribed pose.
    #
    # Locking is deliberately left alone. The eight locked coordinates (subtalar,
    # mtp and both wrists) are not biosym coordinates either, so both models hold
    # them at the same constant and there is nothing to reconcile. Unlocking here
    # would only re-introduce a difference neither model has.
    cs = om.updCoordinateSet()
    for i in range(cs.getSize()):
        cs.get(i).setDefaultClamped(False)
    state = om.initSystem()
    cs = om.getCoordinateSet()
    for name, value in values.items():
        cs.get(name).setValue(state, float(value), False)
    om.assemble(state)
    om.realizePosition(state)

    moved = {
        name: (float(value), cs.get(name).getValue(state))
        for name, value in values.items()
        if abs(cs.get(name).getValue(state) - float(value)) > POSE_TOLERANCE
    }
    assert not moved, (
        "OpenSim's assembler moved the pose, so the two models are no longer being "
        f"compared at the same configuration: {moved}. Any body-position difference "
        "measured here would be an artefact, not a biosym error."
    )
    return om_models.opensim_body_positions(om, state)


def _errors(model, osim_path, q):
    flat = np.asarray(model.run["FK"](
        model.default_states.replace(q=np.asarray(q, dtype=float)),
        model.default_constants)).reshape(-1, 3)
    mine = dict(zip(model.fk_body_names, flat))
    theirs = _opensim_positions(model, osim_path, q)

    missing = sorted(set(theirs) - set(mine))
    assert not missing, f"biosym produced no FK output for {missing}"
    return {n: float(np.linalg.norm(mine[n] - theirs[n])) for n in theirs}


# {model: (locked coordinate names, resulting DOF count)}. The gait3d figure is an
# independent check rather than a restatement of the code: its Autolev source
# (gait3d_pelvis213_FK.al) declares `MotionVariables' q{33}''`, and 37 coordinates
# minus 4 locked is exactly 33.
LOCKED_EXPECTATIONS = {
    "rajagopal2016": ({
        "subtalar_angle_r", "subtalar_angle_l", "mtp_angle_r", "mtp_angle_l",
        "wrist_flex_r", "wrist_flex_l", "wrist_dev_r", "wrist_dev_l",
    }, 29),
    "gait3d_pelvis213": ({
        "wrist_flex_r", "wrist_flex_l", "wrist_dev_r", "wrist_dev_l",
    }, 33),
}


def test_locked_coordinates_are_not_degrees_of_freedom(real_model):
    """A locked coordinate must not be imported as a degree of freedom.

    OpenSim ignores `setValue` on a locked coordinate, so a free import does not
    merely disagree with OpenSim -- it hands an optimiser decision variables the
    model was never meant to have, and they cannot be compared against anything
    because OpenSim will not move them.
    """
    name, model, _path = real_model
    expected, n_dof = LOCKED_EXPECTATIONS[name]
    assert set(model.locked_coordinates) == expected
    free = {coord[2:] for coord in model.coordinates.names}
    assert not (free & expected), f"locked coordinates imported as DOFs: {free & expected}"
    assert model.coordinates.n == n_dof, (
        f"{name} should have {n_dof} degrees of freedom, got {model.coordinates.n}")


def test_every_body_is_exact_at_the_zero_pose(real_model):
    """The polynomial fits are anchored at the default pose, so the zero pose is
    exact by construction and no body has an excuse -- including Rajagopal's
    patella, which used to sit 5.4 cm out because its CustomJoint's two
    translation axes were dropped entirely."""
    _name, model, path = real_model
    errors = _errors(model, path, np.zeros(model.coordinates.n))
    worst = max(errors, key=errors.get)
    assert errors[worst] < EXACT_TOLERANCE, (
        f"'{worst}' is {errors[worst]:.5f} m from OpenSim at the zero pose. "
        f"All: { {k: round(v, 6) for k, v in errors.items()} }"
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_rigid_chain_is_exact_at_random_poses(real_model, seed):
    """Bodies with no spline-coupled joint above them have no approximation to
    hide behind: they must match OpenSim exactly at any pose.

    This is the test that catches a wrong rotation convention or a mirrored axis.
    `hip_l` drives its adduction and rotation axes through `LinearFunction(-1, 0)`;
    assuming +1 reverses the entire left hip, which is invisible at the zero pose
    and shows up here as a large `femur_l` error.
    """
    name, model, path = real_model
    q = _sample_pose(model, _coordinate_ranges(path), seed)
    errors = _errors(model, path, q)

    rigid = {n: e for n, e in errors.items() if n in RIGID_CHAIN[name]}
    assert rigid, "no rigid-chain bodies compared -- RIGID_CHAIN names are stale"
    worst = max(rigid, key=rigid.get)
    assert rigid[worst] < EXACT_TOLERANCE, (
        f"'{worst}' is {rigid[worst]:.5f} m from OpenSim at random pose {seed}, "
        "but nothing above it is spline-coupled, so it should be exact. "
        f"All rigid-chain: { {k: round(v, 6) for k, v in rigid.items()} }"
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_spline_error_is_confined_to_spline_driven_bodies(real_model, seed):
    """Everything else stays within the known cost of linearising the knee splines.

    Bounding it matters: without this the approximation is free to grow silently,
    and there is no line between "the documented tangent-line error" and "a new
    bug in a body below the knee".
    """
    _name, model, path = real_model
    q = _sample_pose(model, _coordinate_ranges(path), seed)
    errors = _errors(model, path, q)
    worst = max(errors, key=errors.get)
    assert errors[worst] < SPLINE_TOLERANCE, (
        f"'{worst}' is {errors[worst]:.4f} m from OpenSim at random pose {seed}, "
        f"beyond the {SPLINE_TOLERANCE} m budgeted for the walker-knee and "
        "patellofemoral polynomial fits. "
        f"All: { {k: round(v, 5) for k, v in errors.items()} }"
    )


# --------------------------------------------------------------------------
# Inverse dynamics
#
# FK only checks where the bodies are. Inverse dynamics additionally exercises
# mass, inertia and the com/inertia re-expression that `convert_body_frame`
# performs -- none of which FK can see, since a body's mass never moves it.
# --------------------------------------------------------------------------

# Per-model torque tolerances, measured rather than assumed.
#
# The anchored fit pins a SimmSpline axis's *value* at the default pose, not its
# *slope* -- and generalized forces are built from the slope (dtheta/dq is the
# Jacobian that projects them). So even the zero pose is only as exact as the
# fit's derivative.
#
# This bites *both* models, so neither is exact in torque at the zero pose even
# though both are exact in position there: Rajagopal is out by 3.6e-4 Nm on the
# knee, gait3d by 1.1e-2 Nm.
#
# gait3d is the worse of the two: its knee translation splines carry 12 knots across a 160 deg
# range, and a single global polynomial converges only algebraically against a
# piecewise-cubic. Measured value error plateaus at ~1e-4 m and will not improve
# with degree (deg 15 is no better than deg 13, with Runge oscillation in the
# slope). That is inherent to the representation, not a bug -- and BioMAC-Sim-
# Toolbox makes the same approximation, using a quartic for these very axes
# (`par__Rknee_x1*q10^4 + ...` in gait3d_pelvis213_FK.al).
#
# Tightening these means evaluating the SimmSpline itself rather than fitting it.
TORQUE_TOLERANCE = {           # N / Nm at the zero pose
    "rajagopal2016": 1e-3,
    "gait3d_pelvis213": 2e-2,
}
TORQUE_SPLINE_TOLERANCE = {    # N / Nm at random poses
    "rajagopal2016": 1e-2,
    "gait3d_pelvis213": 5e-2,
}


def _biosym_tau(model, q, qd, qdd):
    states = model.default_states.replace(
        q=np.asarray(q, float), qd=np.asarray(qd, float), qdd=np.asarray(qdd, float),
        ext_forces=np.zeros(model.ext_forces.n),
        ext_torques=np.zeros(model.ext_torques.n),
    )
    return np.asarray(model.run["rnea"](states, model.default_constants)).reshape(-1)


def _opensim_tau(model, osim_path, q, qd, qdd):
    """Generalized forces from OpenSim's InverseDynamicsSolver, in biosym's order.

    Locked and coupler-driven coordinates still carry a mobility in OpenSim while
    biosym has no coordinate for them, so their values, speeds and accelerations
    are supplied explicitly and their generalized force is folded onto the driver
    by the chain rule -- exactly the projection biosym's RNEA does internally.
    """
    coords = om_models.coord_map(model, q)
    speeds = om_models.coord_map(model, qd)
    accels = om_models.coord_map(model, qdd)

    driven = dict(model.driven_coordinates)
    for dep, spec in driven.items():
        drv, a, b = spec["coordinate"], spec["scale"], spec["offset"]
        coords[dep] = a * coords[drv] + b
        speeds[dep] = a * speeds[drv]
        accels[dep] = a * accels[drv]
    for name, value in model.locked_coordinates.items():
        coords[name], speeds[name], accels[name] = float(value), 0.0, 0.0

    om = opensim.Model(osim_path)
    cs = om.updCoordinateSet()
    for i in range(cs.getSize()):
        cs.get(i).setDefaultClamped(False)
    state = om.initSystem()

    # Compare pure multibody dynamics on both sides. `InverseDynamicsSolver`
    # accounts for every force in the model, and these models carry muscles
    # (93 Thelen2003 in gait3d) that biosym does not load -- their passive fibre
    # force alone put OpenSim 5783 Nm apart from biosym on `lumbar_extension`
    # while every other coordinate agreed to 1e-12. Disabling them makes the two
    # sides compute the same quantity; biosym's RNEA is called with zero external
    # forces for the same reason.
    forces = om.updForceSet()
    for i in range(forces.getSize()):
        forces.get(i).setAppliesForce(state, False)

    cs = om.getCoordinateSet()
    for name, value in coords.items():
        cs.get(name).setValue(state, float(value), False)
    om.assemble(state)

    u_index = _u_index_map(om, state)
    for name, value in speeds.items():
        cs.get(name).setSpeedValue(state, float(value))
    om.realizeVelocity(state)

    udot = opensim.Vector(state.getNU(), 0.0)
    for name, value in accels.items():
        udot.set(u_index[name], float(value))

    tau = opensim.InverseDynamicsSolver(om).solve(state, udot)
    folded = {name: tau.get(u_index[name]) for name in coords}
    for dep, spec in driven.items():
        folded[spec["coordinate"]] += spec["scale"] * folded.pop(dep)
    for name in model.locked_coordinates:
        folded.pop(name, None)

    return np.array([folded[name] for name in om_models.coord_map(model, q)])


def _u_index_map(om, state):
    """{coordinate name: index in Simbody's mobility vector}, found by probing.

    CoordinateSet order is not mobility order, and the direct lookups
    (`Coordinate.getSystemYIndex`, `SimbodyMatterSubsystem.getMobilizedBody`) are
    not exposed in these bindings, so set each speed to a unique sentinel and read
    back which slot of u it lands in.
    """
    cs = om.getCoordinateSet()
    names = [cs.get(i).getName() for i in range(cs.getSize())]
    for name in names:
        cs.get(name).setSpeedValue(state, 0.0)

    mapping = {}
    for k, name in enumerate(names):
        sentinel = float(k + 1)
        cs.get(name).setSpeedValue(state, sentinel)
        u = state.getU()
        matches = [i for i in range(u.size()) if abs(u.get(i) - sentinel) < 1e-12]
        assert len(matches) == 1, f"could not locate u index for '{name}'"
        mapping[name] = matches[0]
        cs.get(name).setSpeedValue(state, 0.0)
    return mapping


def test_gravity_torques_match_at_the_zero_pose(real_model):
    """Static gravity compensation: the simplest case, and the one that isolates
    com/inertia frame handling from Coriolis effects. Exact here, because the
    polynomial fits are anchored at this pose."""
    name, model, path = real_model
    n = model.coordinates.n
    zeros = np.zeros(n)
    mine = _biosym_tau(model, zeros, zeros, zeros)
    theirs = _opensim_tau(model, path, zeros, zeros, zeros)
    worst = int(np.argmax(np.abs(mine - theirs)))
    assert np.abs(mine - theirs).max() < TORQUE_TOLERANCE[name], (
        f"gravity torque on '{model.coordinates.names[worst]}' differs by "
        f"{abs(mine[worst] - theirs[worst]):.3e}: biosym {mine[worst]:.6f} vs "
        f"OpenSim {theirs[worst]:.6f}"
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_inverse_dynamics_matches_opensim(real_model, seed):
    """Full inverse dynamics at a random (q, qd, qdd): gravity, Coriolis and
    inertial terms together, against OpenSim's own solver."""
    name, model, path = real_model
    ranges = _coordinate_ranges(path)
    q = _sample_pose(model, ranges, seed)
    rng = np.random.default_rng(1000 + seed)
    qd = rng.uniform(-1.0, 1.0, model.coordinates.n)
    qdd = rng.uniform(-2.0, 2.0, model.coordinates.n)

    mine = _biosym_tau(model, q, qd, qdd)
    theirs = _opensim_tau(model, path, q, qd, qdd)
    worst = int(np.argmax(np.abs(mine - theirs)))
    assert np.abs(mine - theirs).max() < TORQUE_SPLINE_TOLERANCE[name], (
        f"inverse dynamics on '{model.coordinates.names[worst]}' differs by "
        f"{abs(mine[worst] - theirs[worst]):.3e} at pose {seed}: "
        f"biosym {mine[worst]:.6f} vs OpenSim {theirs[worst]:.6f}"
    )
