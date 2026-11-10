"""
The fused contact path must agree with the one it replaces.

`model.run["rnea_contact"]` computes ground contact inside RNEA, from the
recursion's own first pass, instead of evaluating the contact model separately
and passing its forces in through `states.ext_forces`. That is worth 15-43x on
compile and 120-150x on the Jacobian for a 3D model, and it is only worth
anything at all if the two paths compute the same thing.

They are genuinely different implementations -- a lambdified SymPy expression
that re-derives each contact point's forward kinematics, against array
operations on a numeric recursion -- so this is a real cross-check, not a
tautology. It has already earned its keep: it caught `model.rigid_bodies` and
RNEA's `body_specs` having different body orderings (depth-first per limb
against parents-before-children), which showed up as a plausible 0.1 N m in 734
rather than as an obvious failure.

Both Jacobians are compared as well as the primal, because a wrong velocity
term (`v_O + omega x r`) is invisible at rest. The body-index mapping is
asserted structurally on top of that, since it is an invariant with a name and
a numeric check only notices it when the confused bodies are far enough apart.
"""

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import biosym.utils.states as sm
from biosym.constraints import dynamics as dyn
from biosym.model.model import load_model
from biosym.utils.aba import build_contact_hook, _build_runtime_model


MODELS = {
    "gait2d_huntcrossley": "tests/models/gait2d_huntcrossley/gait2d_huntcrossley.yaml",
    "gait2d_springdamper": "tests/models/gait2d/gait2d.yaml",
}


@pytest.fixture(scope="module", params=sorted(MODELS))
def contact_model(request):
    name = request.param
    model = load_model(MODELS[name], compile_eom=False)
    if "rnea_contact" not in model.run:
        pytest.skip(f"{name} has no contact model to fuse")
    return name, model


def axis_normalization_floor(model):
    """How far the two paths may disagree before a bug is implicated.

    RNEA normalizes every joint axis (`aba._normalize_joint_axis`); the symbolic
    forward kinematics the contact model is built on does not. A model that
    stores a non-unit axis therefore rotates at very slightly different rates in
    the two paths, and every velocity-dependent quantity inherits that. It is a
    pre-existing inconsistency between biosym's two dynamics paths, not
    something the fusion introduced -- the fused kernel simply inherits RNEA's
    convention.

    gait3d_pelvis213 is the live instance: its oblique foot axes are written to
    six decimals, so ankle/subtalar/mtp are off unit length by ~4e-9.

    Returned as `deviation x lever`, a bound on the resulting relative error in a
    contact-point velocity. Deriving the tolerance from the model beats picking
    one that happens to pass.
    """
    LEVER = 0.3  # m, beyond any foot contact point's distance from its joint
    worst = 0.0
    for joint in model.dicts["joints"]:
        axis = joint.get("joint_axis", joint.get("axis"))
        if axis is None:
            continue
        axis = np.asarray(axis, dtype=float).reshape(-1)
        if axis.size == 3:
            worst = max(worst, abs(1.0 - float(np.linalg.norm(axis))))
    return LEVER * worst


def make_states(model, q, qd):
    return sm.States(
        q=jnp.asarray(q), qd=jnp.asarray(qd),
        qdd=jnp.zeros(model.accs.n),
        tau=jnp.zeros(model.tau.n),
        ext_forces=jnp.zeros(model.ext_forces.n),
        ext_torques=jnp.zeros(model.ext_torques.n),
        gc_model=jnp.zeros(model.default_states.gc_model.shape[0]),
        actuator_model=jnp.zeros(model.default_states.actuator_model.shape[0]),
    )


def poses(model, n_random=6, seed=0):
    """Poses chosen to exercise what is most likely to be wrong.

    A contact kernel can be exact at the default pose and wrong everywhere else,
    and the velocity-dependent terms (damping, friction, the dissipation clamp)
    are invisible at rest -- so penetrating, clear, sliding and separating cases
    are included explicitly rather than left to random sampling.
    """
    rng = np.random.default_rng(seed)
    nq, nqd = model.coordinates.n, model.speeds.n
    names = model.coordinates.names
    ty = names.index("q_pelvis_ty") if "q_pelvis_ty" in names else 1
    zero_q, zero_qd = np.zeros(nq), np.zeros(nqd)

    def at(height, qd=None):
        q = zero_q.copy()
        q[ty] = height
        return q, (zero_qd.copy() if qd is None else qd)

    # Heights are model-relative: probe for one where contact is actually loaded
    # rather than assuming a number that suits one model's foot geometry.
    touch = _loaded_height(model, ty)

    out = [
        ("in contact", *at(touch)),
        ("penetrating", *at(touch - 0.03)),
        ("clear of ground", *at(touch + 0.40)),
    ]
    sliding = zero_qd.copy(); sliding[0] = 1.5
    out.append(("sliding", *at(touch, sliding)))
    descending = zero_qd.copy(); descending[ty] = -2.0
    out.append(("descending (dissipation)", *at(touch, descending)))
    separating = zero_qd.copy(); separating[ty] = +2.0
    out.append(("separating (dissipation clamp)", *at(touch, separating)))

    for i in range(n_random):
        q = 0.2 * rng.standard_normal(nq)
        q[ty] = touch + 0.05 * rng.standard_normal()
        out.append((f"random {i}", q, 0.5 * rng.standard_normal(nqd)))
    return out


def _loaded_height(model, ty):
    """Lowest scanned pelvis height at which the contact model carries load."""
    constants = model.default_constants
    for height in np.arange(1.4, 0.0, -0.02):
        q = np.zeros(model.coordinates.n)
        q[ty] = height
        states = make_states(model, q, np.zeros(model.speeds.n))
        forces, _ = model.run["gc_model"](states, constants)
        if float(jnp.abs(jnp.asarray(forces)).max()) > 1.0:
            return float(height)
    return 0.9


def reference_tau(model, states, constants):
    """The unfused path: contact model -> states.ext_forces -> RNEA."""
    return model.run["rnea"](dyn.calc_forces(states, model, constants), constants)


def relative_error(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1.0))


def test_fused_tau_matches_unfused(contact_model):
    name, model = contact_model
    constants = model.default_constants
    tol = max(10 * axis_normalization_floor(model), 1e-11)

    worst = 0.0
    for label, q, qd in poses(model):
        states = make_states(model, q, qd)
        fused = model.run["rnea_contact"](states, constants)
        reference = reference_tau(model, states, constants)
        error = relative_error(fused, reference)
        assert error <= tol, (
            f"{name} @ {label}: fused tau differs from the unfused path by "
            f"{error:.2e} (tolerance {tol:.1e})"
        )
        worst = max(worst, error)
    print(f"\n[{name}] worst tau error {worst:.2e} (tolerance {tol:.1e})")


def test_contact_body_indices_follow_the_recursions_ordering(contact_model):
    """The body indices handed to the recursion must be in *its* ordering.

    Checked structurally rather than numerically. `model.rigid_bodies` is
    depth-first per limb and RNEA's `body_specs` puts parents before children,
    so for gait2d they are

        rigid_bodies : pelvis, femur_r, tibia_r, foot_r, femur_l, tibia_l, foot_l
        body_specs   : pelvis, femur_r, femur_l, tibia_r, tibia_l, foot_r, foot_l

    Building the contact spec against the wrong one reads one body's kinematics
    for another. That is worth asserting directly: it is an invariant with a
    name, and the numeric tests can only catch it when the two bodies happen to
    be far enough apart to matter.
    """
    name, model = contact_model
    _callback, slots = build_contact_hook(model)
    body_order = [s["name"] for s in _build_runtime_model(model)["body_specs"]]
    spec = model.gc_model.kinematics_spec(model, body_order)

    assert len(slots) == len(body_order)

    # Every body the contact model knows must resolve to the caller's body of the
    # same name.
    for kin_index, name_ in enumerate(model.gc_model._kin.body_names):
        resolved = body_order[int(spec["caller_index"][kin_index])]
        assert resolved == name_, (
            f"{name}: contact-model body '{name_}' resolved to '{resolved}' -- the "
            "spec was built against a different body ordering than the recursion uses"
        )

    # And every slot must point back at the same body from the other direction.
    for body_index, slot in enumerate(slots):
        if slot >= 0:
            assert model.gc_model.get_bodies()[slot] == body_order[body_index], (
                f"{name}: slot {slot} maps to "
                f"'{model.gc_model.get_bodies()[slot]}' but body {body_index} is "
                f"'{body_order[body_index]}'"
            )


def test_fused_jacobians_match(contact_model):
    """d tau/d q and d tau/d qd -- what the OCP actually consumes.

    The primal can agree while a velocity term is wrong, because the structured
    poses put most velocities at zero; the qd Jacobian is where that shows.
    """
    name, model = contact_model
    constants = model.default_constants
    tol = max(10 * axis_normalization_floor(model), 1e-11)

    label, q, qd = poses(model)[-1]           # a random pose, everything nonzero
    q, qd = jnp.asarray(q), jnp.asarray(qd)
    states = make_states(model, q, qd)

    fused_q = jax.jacobian(lambda x: model.run["rnea_contact"](states.replace(q=x), constants))(q)
    fused_v = jax.jacobian(lambda v: model.run["rnea_contact"](states.replace(qd=v), constants))(qd)
    ref_q = jax.jacobian(lambda x: reference_tau(model, states.replace(q=x), constants))(q)
    ref_v = jax.jacobian(lambda v: reference_tau(model, states.replace(qd=v), constants))(qd)

    assert relative_error(fused_q, ref_q) <= tol, (
        f"{name} @ {label}: d tau/d q differs by {relative_error(fused_q, ref_q):.2e}")
    assert relative_error(fused_v, ref_v) <= tol, (
        f"{name} @ {label}: d tau/d qd differs by {relative_error(fused_v, ref_v):.2e}")


@pytest.mark.skip(reason="ABA tests disabled for now: the CI runner aborts in the XLA compile")
def test_fused_aba_matches_and_keeps_its_jvp_consistent(contact_model):
    """ABA's fused path, primal and tangent.

    ABA is the riskier of the two to fuse. Its derivative is a hand-written
    `custom_jvp` that solves `M dqdd = -dr/dtheta` with `r` an RNEA residual
    computed by a *separate* copy of the recursion, so contact has to be added
    to both or the tangent silently disagrees with its own primal -- and
    `_apply_M_inv` must be left alone, since a configuration-dependent force has
    no place in an inertia solve.

    Both paths are given the same `tau` here. `calc_forces` overwrites
    `states.tau` with the actuator model's output, so feeding it to one side and
    not the other compares two different problems (which is what the fused
    dynamics residual uses `calc_actuator_forces` for).
    """
    name, model = contact_model
    if "aba_contact" not in model.run:
        pytest.skip(f"{name} has no ABA (driven joints exclude it)")
    constants = model.default_constants
    tol = max(10 * axis_normalization_floor(model), 1e-11)

    def fused(states):
        return model.run["aba_contact"](
            dyn.calc_actuator_forces(states, model, constants), constants)

    def unfused(states):
        return model.run["aba"](dyn.calc_forces(states, model, constants), constants)

    for label, q, qd in poses(model, n_random=3):
        states = make_states(model, q, qd)
        assert relative_error(fused(states), unfused(states)) <= tol, (
            f"{name} @ {label}: fused ABA qdd differs from the unfused path")

    label, q, qd = poses(model)[-1]
    q = jnp.asarray(q)
    states = make_states(model, q, qd)
    jac_fused = jax.jacobian(lambda x: fused(states.replace(q=x)))(q)
    jac_unfused = jax.jacobian(lambda x: unfused(states.replace(q=x)))(q)
    assert relative_error(jac_fused, jac_unfused) <= tol, (
        f"{name}: fused ABA's d(qdd)/dq differs from the unfused path -- the "
        "custom_jvp's residual and its primal have gone out of step")


def test_huntcrossley_rejects_radiusless_geometry():
    """A Hunt-Crossley contact *point* is a category error, and must say so.

    C = 0.4714 * E* * sqrt(R), so radius 0 gives no force whatsoever. Before this
    check the radius never entered the formula at all, so such a model appeared
    to work while consuming a plane-strain modulus as a coefficient of x^1.5.
    """
    from biosym.model.contact.contact_geometries.contact_point import ContactPoint
    from biosym.model.contact.contact_geometries.contact_halfspace import ContactHalfSpace
    from biosym.model.contact.contact_models.contact_huntcrossley import HuntCrossley

    point = ContactPoint("heel_r", "foot_r", pos=[0.0, 0.0, 0.0])
    ground = ContactHalfSpace("ground", "ground_frame")

    with pytest.raises(ValueError, match=r"needs a sphere radius"):
        HuntCrossley([(point, ground)], stiffness=1e6, dissipation=2.0,
                     static_friction=0.8, dynamic_friction=0.8, viscous_friction=0.5)


def test_hertz_coefficient_matches_simbody():
    """The E* -> coefficient conversion, against an independently generated value.

    BioMAC-Sim-Toolbox's generated contact code records
    `C_hertz = 8.432740e+04 N/m^1.5 (R=0.032 m, S=1000000.0)`; reproducing it
    exactly is what pins down that `stiffness` is the plane-strain modulus and
    not the coefficient itself.
    """
    from biosym.model.contact.contact_models.contact_huntcrossley import hertz_coefficient

    assert hertz_coefficient(1.0e6, 0.032) == pytest.approx(8.432740e4, rel=1e-6)
    # C scales with sqrt(R) -- the property that makes radius 0 degenerate.
    assert hertz_coefficient(1.0e6, 0.0) == 0.0
