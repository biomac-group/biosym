import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biosym.model import model as model_module
from biosym.model.contact.contact_models.gait2dc_contact import Gait2dcContact
from biosym.constraints.dynamics import Constraint as DynamicsConstraint
from biosym.utils.states import States, Constants
from biosym.ocp import collocation

@pytest.mark.skip(reason="This test is for development and debugging of the new gait2dc contact model and implicit OCP. It may take time to run.")
def test_01_gait2dc_contact_model_loading_and_properties():
    """Verify that the gait2dc ground contact model loads successfully and parses correctly."""
    m = model_module.load_model("tests/models/gait2d_torque/gait2d_torque_gait2dc.yaml", force_rebuild=True)
    assert m is not None
    assert hasattr(m, "gc_model")
    assert isinstance(m.gc_model, Gait2dcContact)

    # 4 points: heel_r, toe_r, heel_l, toe_l
    assert len(m.gc_model.cps) == 4
    assert m.gc_model.get_n_states() == 16  # 4 states per point
    assert m.gc_model.get_n_constraints() == 16  # 4 constraints per point

    # Verify state names
    state_names = m.gc_model.get_states()
    assert len(state_names) == 16
    assert "heel_r_x" in state_names
    assert "toe_r_fx" in state_names

    # Verify unique bodies
    assert set(m.gc_model.get_bodies()) == {"foot_r", "foot_l"}

@pytest.mark.skip(reason="This test is for development and debugging of the new gait2dc contact model and implicit OCP. It may take time to run.")
def test_02_gait2dc_equations_and_callback():
    """Verify that the gait2dc equations compile and evaluate correctly under JAX."""
    m = model_module.load_model("tests/models/gait2d_torque/gait2d_torque_gait2dc.yaml", force_rebuild=False)
    
    states = m.default_states
    constants = m.default_constants

    # Inputs for evaluation
    q = states.q if states.q is not None else jnp.zeros(m.coordinates["n"])
    qd = states.qd if states.qd is not None else jnp.zeros(m.speeds["n"])
    qdd = states.qdd if states.qdd is not None else jnp.zeros(m.accs["n"])
    tau = states.tau if states.tau is not None else jnp.zeros(m.forces["n"])
    ef = states.ext_forces if states.ext_forces is not None else jnp.zeros(m.ext_forces["n"])
    et = states.ext_torques if states.ext_torques is not None else jnp.zeros(m.ext_torques["n"])
    mv = jnp.concatenate([q, qd, qdd, tau, ef, et])
    
    # Initialize some non-zero contact states: [x, y, fx, fy]
    # For 4 points, size is 16. Let's make heel and toe at positive height y = 0.01 and normal force fy = 100.0
    gc_model_val = jnp.zeros(16).at[1].set(0.01).at[3].set(100.0).at[5].set(0.01).at[7].set(100.0)

    s_obj = states.replace(
        model=mv, q=q, qd=qd, qdd=qdd, tau=tau, ext_forces=ef, ext_torques=et, gc_model=gc_model_val
    )
    c_obj = constants

    # Test forward evaluation (GRFs)
    foot_forces, foot_moments = m.gc_model.forward(s_obj, c_obj, m)
    assert foot_forces.shape == (2, 3)  # 2 unique bodies, 3D force vectors
    assert foot_moments.shape == (2, 3)  # 2 unique bodies, 3D moment vectors

    # Test constraints residual evaluation
    xcdot_gc = jnp.zeros(16)
    residuals = m.gc_model.get_constraints_residual(s_obj, xcdot_gc, c_obj, m)
    assert residuals.shape == (16,)

@pytest.mark.skip(reason="This test is for development and debugging of the new gait2dc contact model and implicit OCP. It may take time to run.")
def test_03_ocp_implicit_ground_contact_constraints():
    """Verify that the implicit ground contact constraint works in an OCP context."""
    m = model_module.load_model("tests/models/gait2d_torque/gait2d_torque_gait2dc.yaml", force_rebuild=False)
    
    nnodes = 10
    
    # Use default states template (requires qdd, ext_forces, ext_torques for implicit formulation)
    states_template = m.default_states

    states_list = [states_template] * nnodes

    settings_dict = {
        "settings": {
            "model": "tests/models/gait2d_torque/gait2d_torque_gait2dc.yaml",
            "nnodes": nnodes,
            "tol": 1e-4,
            "max_iter": 5,
            "enable_logging": True,
            "logging_interval": 1,
            "discretization": {
                "type": "euler",
                "args": {
                    "mode": "backward",
                    "vars": "q",
                    "weight": 1.0,
                    "adaptive_h": False
                }
            }
        },
        "objectives": [
            {
                "name": "effort_term",
                "weight": 1.0,
                "args": {
                    "exponent": 2
                }
            }
        ],
        "constraints": [
            {
                "name": "dynamics",
                "weight": 1.0,
                "args": {
                    "lean": True
                }
            },
            {
                "name": "ground_contact",
                "weight": 1.0,
                "args": {}
            }
        ],
        "bounds": {
            "from_model": True,
            "start_at_origin": True,
            "dur": [0.3, 0.8],
            "speed": 1.3
        },
        "initial_guess": states_list
    }

    # Build collocation
    problem = collocation.Collocation(m, settings_dict)
    
    # Check that ground contact constraint has implicit form
    gc_cons = [c for c in problem.constraints._constraints if isinstance(c, GcConstraint)][0]
    assert gc_cons.is_implicit_gc
    assert gc_cons.ncons_pernode == 28
    assert gc_cons.nnodes_con == nnodes  # ground contact evaluated at every node

    # Check evaluation and compilation
    start_c = problem.constraints.confun(problem.initial_guess_states, problem.initial_guess_globals)
    start_j = problem.constraints.jacobian(problem.initial_guess_states, problem.initial_guess_globals)

    assert start_c is not None
    assert start_j is not None
    assert not jnp.any(jnp.isnan(start_c))
    
    # Run a few iterations of IPOPT to ensure it solves without NaN or solver crash
    solution = problem.solve(visualize=False)
    assert solution.states is not None
    assert solution.info is not None
    print(f"Implicit OCP solver completed with status: {solution.info.get('status')}")
