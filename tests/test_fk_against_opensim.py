"""Forward kinematics must agree with OpenSim, including rotated joint frames.

OpenSim defines a joint with two `PhysicalOffsetFrame`s -- one on the parent body,
one on the child -- each carrying a translation *and an orientation*. biosym
compresses that by redefining each body's origin to be the joint's child frame
(`OsimParser.convert_body_frame`), which folds the child-side rotation into the
body's com/inertia and into its outgoing joint offsets.

The parent-side rotation is stored as `body["body_orientation"]` and must be applied
when that frame is *placed* relative to its parent. Nothing else can substitute for
it: the offsets it accompanies have already been expressed in the rotated frame, so
composing them without the rotation silently mislocates every descendant body.

Covered across several joint configurations (see `tests/opensim_models.py`) and at
random poses. Random poses are what distinguish a correct rotation from a
double-applied or transposed one -- at q = 0 every convention agrees, because the
joint's own rotation is identity there.
"""

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)

opensim = pytest.importorskip("opensim")

from biosym.model import model as model_module
from tests import opensim_models as om_models

TOL = 1e-6  # metres


@pytest.fixture(scope="module", params=om_models.CONFIGS)
def case(request, tmp_path_factory):
    config = request.param
    path = om_models.build_model(
        tmp_path_factory.mktemp(f"fk_{config}") / f"{config}.osim", config)
    return config, model_module.BiosymModel(path, compile_eom=False), path


def _position_errors(model, osim_path, q):
    state = model.default_states.replace(q=np.asarray(q, dtype=float))
    flat = np.asarray(model.run["FK"](state, model.default_constants)).reshape(-1, 3)
    # FK rows follow model.body_origins (pre-order DFS), NOT model.dicts["bodies"].
    mine = dict(zip(model.fk_body_names, flat))

    om, st = om_models.opensim_state(osim_path, om_models.coord_map(model, q))
    theirs = om_models.opensim_body_positions(om, st)

    # Every body OpenSim knows about must be matched. Silently intersecting the two
    # name sets is how a model with a broken topology (one whose bodies biosym never
    # even built) passes with a single body compared.
    missing = sorted(set(theirs) - set(mine))
    assert not missing, (
        f"biosym has no FK output for {missing}; it built {sorted(mine)}. "
        "The bodies did not survive parsing -- this is a topology bug, not a "
        "tolerance failure."
    )
    return {n: float(np.linalg.norm(mine[n] - theirs[n])) for n in theirs}


def _assert_matches(model, path, q, what):
    errors = _position_errors(model, path, q)
    assert errors, "no bodies compared -- name mapping is wrong"
    worst = max(errors, key=errors.get)
    assert errors[worst] < TOL, (
        f"FK disagrees with OpenSim at {what}: '{worst}' off by {errors[worst]:.4f} m. "
        f"All: { {k: round(v, 5) for k, v in errors.items()} }"
    )


def test_fk_matches_opensim_at_zero_pose(case):
    config, model, path = case
    _assert_matches(model, path, np.zeros(model.coordinates.n), f"the zero pose [{config}]")


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_fk_matches_opensim_at_random_poses(case, seed):
    config, model, path = case
    rng = np.random.default_rng(seed)
    q = rng.uniform(-1.2, 1.2, model.coordinates.n)
    # Keep translational coordinates small so slide DOFs stay inside their range.
    for i, name in enumerate(model.coordinates.names):
        if name.endswith(("_slide", "_tx", "_ty", "_tz")):
            q[i] = rng.uniform(-0.2, 0.2)
    _assert_matches(model, path, q, f"a random pose (seed {seed}) [{config}]")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_body_kinematics_matches_fk(case, seed):
    """The contact model's own kinematics (BodyKinematics) must place every body
    where the model's FK does -- including bodies below driven joints (a
    CustomJoint's secondary axes), which own no coordinate of their own."""
    import jax.numpy as jnp
    from biosym.model.contact.body_kinematics import BodyKinematics

    config, model, _ = case
    rng = np.random.default_rng(seed)
    q = rng.uniform(-1.0, 1.0, model.coordinates.n)
    for i, name in enumerate(model.coordinates.names):
        if name.endswith(("_slide", "_tx", "_ty", "_tz")):
            q[i] = rng.uniform(-0.2, 0.2)

    state = model.default_states.replace(q=q)
    constants = model.default_constants
    flat = np.asarray(model.run["FK"](state, constants)).reshape(-1, 3)
    expected = dict(zip(model.fk_body_names, flat))

    kin = BodyKinematics(model)
    _, p = kin.poses(jnp.asarray(q), jnp.asarray(constants.filter("model").to_array()))
    p = np.asarray(p)
    for name in kin.body_names:
        err = np.linalg.norm(p[kin.index(name)] - expected[name])
        assert err < TOL, f"[{config}] '{name}': BodyKinematics differs from FK by {err:.2e} m"


def test_welded_body_is_placed_correctly(tmp_path_factory):
    """The zero-DOF branch of the frame builder is separate code, and a weld hanging
    off a rotated frame is exactly where a dropped orientation hides."""
    path = om_models.build_model(
        tmp_path_factory.mktemp("fk_weld") / "weld.osim", "weld_rotated")
    model = model_module.BiosymModel(path, compile_eom=False)
    errors = _position_errors(model, path, np.zeros(model.coordinates.n))
    assert "tip" in errors, "welded body missing from FK output"
    assert errors["tip"] < TOL, f"welded body misplaced by {errors['tip']:.4f} m"


def test_driven_body_moves_and_is_not_a_dof(tmp_path_factory):
    """A coupler-driven body must stay a real, moving body -- not be welded in place.

    Welding it is the easy way out and is wrong: the patella tracks the knee, and
    freezing it at a fixed offset misplaces it (5.4 cm on Rajagopal2016) and drops
    its contribution to the dynamics. What it must *not* do is add a degree of
    freedom, since its value is determined by its driver.
    """
    path = om_models.build_model(
        tmp_path_factory.mktemp("fk_coupled") / "coupled.osim", "coupled_rotated")
    model = model_module.BiosymModel(path, compile_eom=False)

    # Driven, therefore not a coordinate ...
    assert "q_patella_angle" not in model.coordinates.names
    assert "patella_angle" in model.driven_coordinates
    assert model.driven_coordinates["patella_angle"]["coordinate"] == "elbow_angle"

    # ... but still a body, and still rotating with its driver.
    #
    # Its *origin* is deliberately not checked: the patella hangs off the parent
    # segment, so its own rotation does not move its own origin (the same is true on
    # Rajagopal2016, where the patella pivots on the femur). What a weld would
    # destroy is the orientation, so that is what to assert.
    assert "patella" in model.fk_body_names

    import sympy
    elbow = model.coordinates.names.index("q_elbow_angle")
    dcm = model.reference_frames["patella"].dcm(model.ground_frame)

    def orientation(elbow_angle):
        subs = {sym: 0.0 for sym in model._dynamic_q}
        subs[model._dynamic_q[elbow]] = elbow_angle
        return np.array(sympy.Matrix(dcm).subs(subs).evalf(), dtype=float)

    turned = np.abs(orientation(0.8) - orientation(0.0)).max()
    assert turned > 1e-3, (
        f"driven body did not rotate with its driver (max DCM change {turned:.2e}) "
        "-- it is welded, not driven"
    )


def test_fk_body_names_matches_fk_row_order(case):
    """`model.dicts['bodies']` order is NOT the FK row order; conflating them
    produces a silently shifted comparison."""
    _config, model, _path = case
    assert len(model.fk_body_names) == len(model.dicts["bodies"])
    assert set(model.fk_body_names) == {b["name"] for b in model.dicts["bodies"]}
