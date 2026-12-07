"""
The law rows of an implicit contact model built from RNEA's own kinematics must equal the ones from the contact model's
separate kinematics pass, in value and in derivative -- and they must be part of the dynamics residual without changing
its dynamics rows.

The two are different implementations (the contact model's jvp-based `_geometry_kinematics` against the recursion's
per-body rotations, positions and spatial velocities), so this is a real cross-check. The derivatives are compared as well
because a wrong velocity term is invisible at rest.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import biosym.utils.states as sm
from biosym.constraints import dynamics as dyn
from biosym.model.model import load_model

SRC = Path(__file__).parent / "models"


@pytest.fixture(scope="module", params=["wrench", "cop"])
def model(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("implicit_" + request.param)
    for name in ("gait2d.xml",):
        shutil.copy(SRC / "gait2d" / name, folder / name)
    shutil.copy(SRC / "gait2d_huntcrossley" / "gait2d_actuators.xml", folder)
    xml = (SRC / "gait2d_huntcrossley" / "gait2d_ground_contact_huntcrossley.xml").read_text()
    xml = xml.replace("<ground_contact_model", f'<ground_contact_model implicit="true" contact_states="{request.param}"', 1)
    (folder / "gait2d_ground_contact_huntcrossley.xml").write_text(xml)
    shutil.copy(SRC / "gait2d_huntcrossley" / "gait2d_huntcrossley.yaml", folder)
    m = load_model(str(folder / "gait2d_huntcrossley.yaml"), compile_eom=False)
    if "rnea_law" not in m.run:
        pytest.skip("no implicit contact law on the RNEA backend")
    return m


def _states(model, seed):
    rng = np.random.default_rng(seed)
    nq, nc = model.coordinates.n, model.default_states.gc_model.shape[0]
    q = 0.2 * rng.standard_normal(nq)
    q[1] += 0.9
    return sm.States(
        q=jnp.asarray(q), qd=jnp.asarray(0.5 * rng.standard_normal(model.speeds.n)),
        qdd=jnp.zeros(model.accs.n), tau=jnp.zeros(model.tau.n),
        ext_forces=jnp.zeros(model.ext_forces.n), ext_torques=jnp.zeros(model.ext_torques.n),
        gc_model=jnp.asarray(0.1 * rng.standard_normal(nc)),
        actuator_model=jnp.zeros(model.default_states.actuator_model.shape[0]),
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_law_rows_equal_the_separate_pass(model, seed):
    gc, constants = model.gc_model, model.default_constants
    states = dyn._materialize(_states(model, seed), model)
    _, law = model.run["rnea_law"](states, constants)
    ref = gc._residual(states, constants, model)
    np.testing.assert_allclose(np.asarray(law), np.asarray(ref), rtol=1e-8, atol=1e-8)


def test_law_row_derivatives_equal_the_separate_pass(model):
    gc, constants = model.gc_model, model.default_constants
    states = dyn._materialize(_states(model, 3), model)
    fused = jax.jacobian(lambda s: model.run["rnea_law"](s, constants)[1])(states)
    ref = jax.jacobian(lambda s: gc._residual(s, constants, model))(states)
    for field in ("q", "qd", "gc_model"):
        np.testing.assert_allclose(np.asarray(getattr(fused, field)), np.asarray(getattr(ref, field)), rtol=1e-6, atol=1e-7)


def test_dynamics_rows_unchanged_and_law_rows_appended(model):
    constants = model.default_constants
    states = dyn._materialize(_states(model, 4), model)
    gc = model.gc_model
    plain = dyn.conf_zero(model, states, constants)
    gc.fused_law = True
    try:
        both = dyn.conf_zero(model, states, constants)
    finally:
        gc.fused_law = False
    n = plain.shape[0]
    assert both.shape[0] == n + gc.get_n_states()
    np.testing.assert_allclose(np.asarray(both[:n]), np.asarray(plain), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(both[n:]), np.asarray(gc._residual(states, constants, model)), rtol=1e-8, atol=1e-8)


# ---------------------------------------------------------------------------
# the assembled dynamics constraint: rows interleaved per node, same values and derivatives as the separate block
# ---------------------------------------------------------------------------
def _config(model_yaml, fused):
    return f"""
collocation:
  name: implicit_fused_test
  settings:
    model: {model_yaml}
    compile_eom: false
    fused_contact: {str(fused).lower()}
    nnodes: 5
    discretization: {{type: euler, args: {{mode: backward, vars: q, weight: 1, adaptive_h: false}}}}
    max_iter: 1
  objectives:
    - name: effort_term
      weight: 1
      args: {{exponent: 2}}
  constraints:
    - name: dynamics
    - name: periodicity
      args: {{symmetry: false, exclude: [0]}}
  bounds:
    from_model: true
    dur: [0.5, 1.0]
    speed: 1.3
"""


def _assemble(ocp, x):
    c = np.asarray(ocp.problem.constraints(x))
    rows, cols = ocp.problem.jacobianstructure()
    vals = np.asarray(ocp.problem.jacobian(x))
    jac = np.zeros((c.size, x.size))
    np.add.at(jac, (np.asarray(rows), np.asarray(cols)), vals)
    return c, jac


def test_assembled_constraint_equals_the_separate_block(tmp_path_factory):
    from biosym.ocp import collocation

    folder = tmp_path_factory.mktemp("implicit_assembled")
    for name in ("gait2d.xml",):
        shutil.copy(SRC / "gait2d" / name, folder / name)
    shutil.copy(SRC / "gait2d_huntcrossley" / "gait2d_actuators.xml", folder)
    xml = (SRC / "gait2d_huntcrossley" / "gait2d_ground_contact_huntcrossley.xml").read_text()
    (folder / "gait2d_ground_contact_huntcrossley.xml").write_text(
        xml.replace("<ground_contact_model", '<ground_contact_model implicit="true"', 1))
    shutil.copy(SRC / "gait2d_huntcrossley" / "gait2d_huntcrossley.yaml", folder)
    yaml_path = str(folder / "gait2d_huntcrossley.yaml")

    out = {}
    for fused in (False, True):
        cfg = folder / f"fused_{fused}.yaml"
        cfg.write_text(_config(yaml_path, fused))
        ocp = collocation.Collocation(str(cfg))
        gc = ocp.model.gc_model
        assert gc.fused_law is fused
        if fused is False:
            x = np.random.default_rng(0).standard_normal(ocp.problem.n if hasattr(ocp.problem, "n") else len(ocp.x0))
            x = np.asarray(ocp.x0) + 0.01 * x
        out[fused] = (_assemble(ocp, x), gc.get_n_states(), ocp.model.coordinates.n, ocp.constraints.c_start[1])

    (c0, j0), nc, nq, n_dyn = out[False]
    (c1, j1), _, _, n_dyn_fused = out[True]
    assert n_dyn == n_dyn_fused               # the law rows moved into the dynamics block, which keeps its size
    nodes = 5                                         # periodic: every node is a dynamics node
    n_act = n_dyn - nodes * nq - nodes * nc           # actuator rows, between the dynamics and the law block
    assert c1.size == c0.size
    # unfused: [dynamics nodes][actuator rows][law rows]; fused: [dynamics + law per node][actuator rows]
    perm_u, perm_f = [], []
    for k in range(nodes):
        perm_u += list(range(k * nq, (k + 1) * nq)) + list(range(nodes * nq + n_act + k * nc, nodes * nq + n_act + (k + 1) * nc))
        perm_f += list(range(k * (nq + nc), (k + 1) * (nq + nc)))
    perm_u += list(range(nodes * nq, nodes * nq + n_act))
    perm_f += list(range(nodes * (nq + nc), nodes * (nq + nc) + n_act))
    perm_u += list(range(n_dyn, c0.size))             # the other constraints keep their place
    perm_f += list(range(n_dyn, c1.size))
    np.testing.assert_allclose(c1[perm_f], c0[perm_u], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(j1[perm_f], j0[perm_u], rtol=1e-6, atol=1e-7)
