"""Inverse dynamics must agree with OpenSim's own InverseDynamicsSolver.

The existing dynamics tests (`test_rnea.py`, `test_run_aba_jvp.py`,
`test_welded_joints.py`) only cross-check biosym's backends against *each other* --
RNEA against ABA, ABA against the mass matrix. They share the same kinematic
assumptions, so a wrong joint frame is invisible to all of them: every backend
computes the same wrong answer consistently.

This is the independent ground truth. OpenSim's `InverseDynamicsSolver.solve(state,
udot)` returns the generalized forces required to produce `udot` at the given
(q, u) -- the same quantity biosym's RNEA computes -- so the two must agree to
numerical precision on every configuration and pose.

Mass, inertia and gravity all feed into this, so it also covers the frame handling
in `convert_body_frame`'s com/inertia rotation, which FK alone cannot check.
"""

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)

opensim = pytest.importorskip("opensim")

from biosym.model import model as model_module
from tests import opensim_models as om_models

TOL = 1e-6  # newtons / newton-metres


@pytest.fixture(scope="module", params=om_models.CONFIGS)
def case(request, tmp_path_factory):
    config = request.param
    path = om_models.build_model(
        tmp_path_factory.mktemp(f"id_{config}") / f"{config}.osim", config)
    return config, model_module.BiosymModel(path, compile_eom=False), path


def _biosym_tau(model, q, qd, qdd):
    """Generalized forces from biosym's RNEA, with no external forces applied."""
    states = model.default_states.replace(
        q=np.asarray(q, float), qd=np.asarray(qd, float), qdd=np.asarray(qdd, float),
        ext_forces=np.zeros(model.ext_forces.n),
        ext_torques=np.zeros(model.ext_torques.n),
    )
    return np.asarray(model.run["rnea"](states, model.default_constants)).reshape(-1)


def _u_index_map(om, state):
    """{coordinate name: index in Simbody's mobility (u) vector}, determined by probe.

    CoordinateSet order is not guaranteed to be mobility order. The obvious lookups
    (`Coordinate.getSystemYIndex`, `SimbodyMatterSubsystem.getMobilizedBody`) are not
    exposed in these Python bindings, so set each coordinate's speed to a unique
    sentinel and read back which slot of u it lands in.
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


def _opensim_tau(model, osim_path, q, qd, qdd):
    """Generalized forces from OpenSim's InverseDynamicsSolver, returned in biosym's
    coordinate order.

    For a model with coupler constraints, OpenSim still carries a mobility for the
    *driven* coordinate, while biosym does not. Its generalized force reaches the
    driver through the chain rule, `tau_driver += (dq_driven/dq_driver) * tau_driven`,
    so fold it in here -- that projection is exactly what biosym's RNEA does
    internally, and comparing without it would be comparing different quantities.
    """
    driven = getattr(model, "driven_coordinates", {}) or {}

    coords = om_models.coord_map(model, q)
    speeds = om_models.coord_map(model, qd)
    accels = om_models.coord_map(model, qdd)
    # OpenSim needs values for the driven coordinates too; assemble() would fix the
    # positions, but speeds and accelerations have to be supplied explicitly.
    for dep, spec in driven.items():
        drv, a, b = spec["coordinate"], spec["scale"], spec["offset"]
        coords[dep] = a * coords[drv] + b
        speeds[dep] = a * speeds[drv]
        accels[dep] = a * accels[drv]

    om, state = om_models.opensim_state(osim_path, coords)
    u_index = _u_index_map(om, state)

    cs = om.getCoordinateSet()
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

    return np.array([folded[name] for name in om_models.coord_map(model, q)])


def _random_state(model, seed):
    rng = np.random.default_rng(seed)
    n = model.coordinates.n
    q = rng.uniform(-1.0, 1.0, n)
    for i, name in enumerate(model.coordinates.names):
        if name.endswith(("_slide", "_tx", "_ty", "_tz")):
            q[i] = rng.uniform(-0.2, 0.2)
    return q, rng.uniform(-1.5, 1.5, n), rng.uniform(-3.0, 3.0, n)


def test_gravity_only_torques_match(case):
    """Static pose, no motion: pure gravity compensation. The simplest case, and the
    one that isolates com/inertia frame handling from Coriolis effects."""
    config, model, path = case
    n = model.coordinates.n
    q = np.zeros(n)
    mine = _biosym_tau(model, q, np.zeros(n), np.zeros(n))
    theirs = _opensim_tau(model, path, q, np.zeros(n), np.zeros(n))
    np.testing.assert_allclose(
        mine, theirs, rtol=1e-6, atol=TOL,
        err_msg=f"gravity torques disagree with OpenSim [{config}]")


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_inverse_dynamics_matches_opensim(case, seed):
    """Full inverse dynamics at random (q, qd, qdd): gravity, Coriolis and inertial
    terms together."""
    config, model, path = case
    q, qd, qdd = _random_state(model, seed)
    mine = _biosym_tau(model, q, qd, qdd)
    theirs = _opensim_tau(model, path, q, qd, qdd)
    np.testing.assert_allclose(
        mine, theirs, rtol=1e-6, atol=TOL,
        err_msg=f"inverse dynamics disagrees with OpenSim (seed {seed}) [{config}]")
