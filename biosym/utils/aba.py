from functools import partial

import numpy as np

from biosym.utils import useful_functions as uf

try:
    import jax
    import jax.numpy as jnp
    from jax import jit, lax
except ImportError:
    jax = None
    jnp = None
    jit = None
    lax = None

HINGE_JOINT = 1
SLIDE_JOINT = 2
DEFAULT_ABA_REGULARIZATION = 0 #1e-10


def get_aba_equations(model):
    """Symbolic ABA generation is no longer supported in this module."""
    raise NotImplementedError("aba.py no longer provides SymPy-based ABA equations; use get_aba_jax_model().")


def aba_step1_kinematics(model, compute_propagation=True):
    """Symbolic ABA helpers are no longer supported in this module."""
    raise NotImplementedError("aba.py no longer exposes SymPy-based ABA steps; use get_aba_jax_model().")


def aba_step2_inertia(model, kinematics):
    """Symbolic ABA helpers are no longer supported in this module."""
    raise NotImplementedError("aba.py no longer exposes SymPy-based ABA steps; use get_aba_jax_model().")


def aba_step3_accelerations(model, kinematics, dynamics):
    """Symbolic ABA helpers are no longer supported in this module."""
    raise NotImplementedError("aba.py no longer exposes SymPy-based ABA steps; use get_aba_jax_model().")


def _build_parent_index_map(bodies):
    body_indices = {body["name"]: index for index, body in enumerate(bodies)}
    parent_indices = []
    children = {index: [] for index in range(len(bodies))}
    roots = []

    for index, body in enumerate(bodies):
        parent_name = body["parent"]
        if parent_name in body_indices:
            parent_index = body_indices[parent_name]
            parent_indices.append(parent_index)
            children[parent_index].append(index)
        else:
            parent_indices.append(-1)
            roots.append(index)

    ordered = []
    queue = list(roots)
    while queue:
        index = queue.pop(0)
        ordered.append(index)
        queue.extend(children[index])

    if len(ordered) != len(bodies):
        ordered = list(range(len(bodies)))

    reorder = {old_index: new_index for new_index, old_index in enumerate(ordered)}
    sorted_bodies = [bodies[index] for index in ordered]
    sorted_parents = []
    for old_index in ordered:
        parent_index = parent_indices[old_index]
        sorted_parents.append(reorder[parent_index] if parent_index != -1 else -1)

    return sorted_bodies, sorted_parents


def _force_index_map(model):
    mapping = {}
    for index, name in enumerate(model.tau.names):
        if name.startswith("t_"):
            mapping[name[2:]] = index
    return mapping


def _state_index_map(names, prefix):
    mapping = {}
    for index, name in enumerate(names):
        if name.startswith(prefix):
            mapping[name[len(prefix) :]] = index
        else:
            mapping[name] = index
    return mapping


def _constant_offset_from_names(model, section):
    """Return the start index of a constants section within the flat constants array.

    The flat array is ordered as: [g, mass, inertia, com, offset].
    """
    offsets = {
        "g": 0,
        "mass": model.g.n,
        "inertia": model.g.n + model.mass.n,
        "com": model.g.n + model.mass.n + model.inertia.n,
        "offset": model.g.n + model.mass.n + model.inertia.n + model.com.n,
    }
    return offsets[section]


def _normalize_joint_axis(axis, joint_name, body_name):
    axis_array = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis_array)
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"Joint '{joint_name}' on body '{body_name}' must define a finite, non-zero axis.")
    return axis_array / norm


def _reject_driven_joints(model):
    """Refuse models containing joints that do not own a degree of freedom.

    ABA's recursion assumes every joint owns an independent degree of freedom: the
    backward sweep solves for one acceleration per joint. A driven joint
    (`q = a*q_driver + b`) breaks that -- its motion belongs to another coordinate,
    so it contributes to the tree's transforms and inertia without owning an
    acceleration of its own.

    Two things produce driven joints, and both must be caught here:
      * a `CoordinateCouplerConstraint` (Rajagopal2016's `knee_angle_r_beta`);
      * a CustomJoint's secondary transform axes, which move as functions of an
        axis handled earlier in the same joint (the walker knee's tibiofemoral
        translations). These never appear in `driven_coordinates`, so checking
        that alone would let a walker-knee model through into a recursion that
        cannot represent it.

    Supporting them properly means either projecting coordinates (`M_red = G^T M G`)
    or gear-coupling the shared DOF inside the recursion. Until then the RNEA /
    mass-matrix path, which does handle driven joints, is the supported route.
    """
    driven = sorted(
        joint["name"]
        for body in model.dicts["bodies"]
        for joint in body.get("joints", [])
        if joint.get("driven_by")
    )
    if driven:
        raise NotImplementedError(
            "ABA is disabled for models with kinematically driven joints. "
            f"These joints are driven by another coordinate: {driven}. "
            "ABA's recursion assumes one independent DOF per joint. Use the RNEA "
            "backend instead (SimulationEnvironment(..., dynamics_backend='rnea'))."
        )


def _pad_polynomials(polynomials):
    """Ascending-coefficient rows padded to a common length -> (dof, degree+1)."""
    if not polynomials:
        return np.zeros((0, 2), dtype=np.float64)
    width = max(2, max(len(p) for p in polynomials))
    padded = np.zeros((len(polynomials), width), dtype=np.float64)
    for row, poly in enumerate(polynomials):
        padded[row, : len(poly)] = poly
    return padded


def _poly_and_derivatives(coefficients, x):
    """Evaluate `p(x)`, `p'(x)` and `p''(x)` for a stack of polynomials.

    `coefficients` is `(dof, degree+1)` ascending, `x` is `(dof,)`. Returns three
    `(dof,)` arrays.

    All three are needed because a driven joint's motion is a *function* of its
    driver, so the chain rule runs all the way to acceleration:

        theta   = p(q)
        theta'  = p'(q) qd
        theta'' = p'(q) qdd + p''(q) qd^2

    The `p''` term vanishes for the affine maps a coupler constraint produces,
    which is why it could be missed; it does not vanish for a knee spline.
    """
    degree = coefficients.shape[1]
    powers = jnp.stack([x ** k for k in range(degree)], axis=1)  # (dof, degree)
    value = jnp.sum(coefficients * powers, axis=1)

    k = jnp.arange(degree, dtype=coefficients.dtype)
    first = jnp.sum(coefficients * k * jnp.concatenate(
        [jnp.zeros_like(powers[:, :1]), powers[:, :-1]], axis=1), axis=1)
    second = jnp.sum(coefficients * k * (k - 1.0) * jnp.concatenate(
        [jnp.zeros_like(powers[:, :2]), powers[:, :-2]], axis=1), axis=1)
    return value, first, second


def _build_runtime_model(model):
    original_bodies = list(model.dicts["bodies"])
    original_body_indices = {body["name"]: index for index, body in enumerate(original_bodies)}
    bodies, parent_indices = _build_parent_index_map(original_bodies)

    q_index_map = _state_index_map(model.coordinates.names, "q_")
    qd_index_map = _state_index_map(model.speeds.names, "qd_")
    tau_index_map = _force_index_map(model)
    # Index of the trailing zero every q/qd/qdd array is padded with; a joint with
    # no coordinate of its own reads from here.
    n_q = model.coordinates.n
    n_qd = model.speeds.n

    const_g_start = _constant_offset_from_names(model, "g")
    const_mass_start = _constant_offset_from_names(model, "mass")
    const_inertia_start = _constant_offset_from_names(model, "inertia")
    const_com_start = _constant_offset_from_names(model, "com")
    const_offset_start = _constant_offset_from_names(model, "offset")
    const_g_indices = np.arange(const_g_start, const_g_start + 3, dtype=np.int32)

    ext_force_body_map = {
        "_".join(name.split("_")[1:-1]): 3 * index for index, name in enumerate(model.ext_forces.names[::3])
    }
    ext_torque_body_map = {
        "_".join(name.split("_")[1:-1]): 3 * index for index, name in enumerate(model.ext_torques.names[::3])
    }

    body_specs = []
    for body_index, body in enumerate(bodies):
        original_body_index = original_body_indices[body["name"]]
        # Welds carry parent/child topology but no DOF (and so no q/qd/tau
        # index): the body stays in the tree, rigidly attached to its parent by
        # the usual fixed offset, still contributing its mass and inertia.
        joints = [j for j in body.get("joints", []) if j.get("type") != "weld"]
        joint_types = []
        joint_axes = []
        q_indices = []
        qd_indices = []
        tau_indices = []
        joint_polys = []
        is_driven = []

        for joint in joints:
            joint_type = joint.get("type")
            if joint_type in {"hinge", "revolute"}:
                joint_types.append(HINGE_JOINT)
            elif joint_type in {"slide", "prismatic"}:
                joint_types.append(SLIDE_JOINT)
            else:
                joint_types.append(0)

            raw_axis = joint.get("axis", [0.0, 0.0, 0.0])
            if joint_type in {"hinge", "revolute", "slide", "prismatic"}:
                joint_axis = _normalize_joint_axis(raw_axis, joint["name"], body["name"])
            else:
                joint_axis = np.asarray(raw_axis, dtype=np.float64)

            joint_axes.append(joint_axis)
            # A driven joint has no q of its own: its motion is a polynomial in
            # some driver's coordinate. Point its indices at that driver and record
            # the coefficients; the sweeps read q/qd/qdd through the polynomial and
            # its derivatives, and any generalized force it develops is projected
            # back onto the driver by the same Jacobian.
            driven = joint.get("driven_by")
            is_driven.append(bool(driven))
            if driven:
                poly = list(driven.get("poly", [driven["offset"], driven["scale"]]))
            else:
                poly = [0.0, 1.0]  # identity: the joint is its own coordinate
            joint_polys.append(poly)

            if driven and driven["coordinate"] is None:
                # A locked coordinate has no driver to read from. Every q/qd/qdd
                # array is padded with one trailing zero for exactly this purpose,
                # so point at that slot: the polynomial is a constant, so whatever
                # is read there is multiplied by zero anyway.
                q_indices.append(n_q)
                qd_indices.append(n_qd)
                tau_indices.append(-1)
            else:
                joint_name = driven["coordinate"] if driven else joint["name"]
                q_indices.append(q_index_map[joint_name])
                qd_indices.append(qd_index_map[joint_name])
                # A driven joint is never actuated in its own right.
                tau_indices.append(-1 if driven else tau_index_map.get(joint_name, -1))

        ext_force_start = ext_force_body_map.get(body["name"])
        ext_torque_start = ext_torque_body_map.get(body["name"])

        body_specs.append(
            {
                "name": body["name"],
                "parent": parent_indices[body_index],
                "body_index": body_index,
                "original_body_index": original_body_index,
                "dof": len(joints),
                "joint_types": tuple(joint_types),
                "joint_axes": np.asarray(joint_axes, dtype=np.float64),
                # Fixed rotation of this body's joint frame, from the source model's
                # joint orientation (OpenSim's PhysicalOffsetFrame orientation,
                # MuJoCo's euler); identity for models that do not rotate their joint
                # frames. Stored transposed because this recursion works in the
                # passive (parent->child) convention -- see _passive_rotation, which
                # is Rodrigues transposed -- whereas rotation_matrix_xyz returns the
                # active child->parent matrix.
                "fixed_rotation": uf.rotation_matrix_xyz(
                    np.asarray(body.get("body_orientation") or (0.0, 0.0, 0.0), dtype=np.float64)
                ).T,
                "q_indices": np.asarray(q_indices, dtype=np.int32),
                "qd_indices": np.asarray(qd_indices, dtype=np.int32),
                # Map from the (possibly shared) driving coordinate to this joint's
                # own motion, as ascending polynomial coefficients:
                #   angle = sum_k joint_polys[j, k] * q[q_index[j]]**k
                # `[0, 1]` (the identity) for ordinary free joints. Rows are padded
                # with zeros to a common degree so this is one rectangular array.
                "joint_polys": _pad_polynomials(joint_polys),
                "is_driven": tuple(is_driven),
                "tau_indices": np.asarray(tau_indices, dtype=np.int32),
                "mass_index": const_mass_start + original_body_index,
                "inertia_indices": np.arange(
                    const_inertia_start + 6 * original_body_index,
                    const_inertia_start + 6 * (original_body_index + 1),
                    dtype=np.int32,
                ),
                "com_indices": np.arange(
                    const_com_start + 3 * original_body_index,
                    const_com_start + 3 * (original_body_index + 1),
                    dtype=np.int32,
                ),
                "offset_indices": np.arange(
                    const_offset_start + 3 * original_body_index,
                    const_offset_start + 3 * (original_body_index + 1),
                    dtype=np.int32,
                ),
                "ext_force_indices": None
                if ext_force_start is None
                else np.arange(ext_force_start, ext_force_start + 3, dtype=np.int32),
                "ext_torque_indices": None
                if ext_torque_start is None
                else np.arange(
                    model.ext_forces.n + ext_torque_start,
                    model.ext_forces.n + ext_torque_start + 3,
                    dtype=np.int32,
                ),
            }
        )

    return {
        "body_specs": tuple(body_specs),
        "g_indices": const_g_indices,
        "n_bodies": len(body_specs),
        "n_q": model.coordinates.n,
        "n_qd": model.speeds.n,
        "n_tau": model.tau.n,
        "n_ext": model.ext_forces.n + model.ext_torques.n,
    }


def _pack_runtime_model_for_jax(runtime_model):
    body_specs = runtime_model["body_specs"]
    n_bodies = runtime_model["n_bodies"]
    n_tau = runtime_model["n_tau"]
    n_ext = runtime_model["n_ext"]
    max_dof = max((spec["dof"] for spec in body_specs), default=0)
    zero_tau_index = n_tau
    zero_ext_index = n_ext

    parent_indices = np.full((n_bodies,), -1, dtype=np.int32)
    dof = np.zeros((n_bodies,), dtype=np.int32)
    joint_types = np.zeros((n_bodies, max_dof), dtype=np.int32)
    joint_axes = np.zeros((n_bodies, max_dof, 3), dtype=np.float64)
    q_indices = np.zeros((n_bodies, max_dof), dtype=np.int32)
    qd_indices = np.zeros((n_bodies, max_dof), dtype=np.int32)
    tau_lookup_indices = np.full((n_bodies, max_dof), zero_tau_index, dtype=np.int32)
    mass_indices = np.zeros((n_bodies,), dtype=np.int32)
    inertia_indices = np.zeros((n_bodies, 6), dtype=np.int32)
    com_indices = np.zeros((n_bodies, 3), dtype=np.int32)
    offset_indices = np.zeros((n_bodies, 3), dtype=np.int32)
    ext_force_indices = np.full((n_bodies, 3), zero_ext_index, dtype=np.int32)
    ext_torque_indices = np.full((n_bodies, 3), zero_ext_index, dtype=np.int32)
    has_ext_force = np.zeros((n_bodies,), dtype=np.bool_)
    has_ext_torque = np.zeros((n_bodies,), dtype=np.bool_)

    for body_index, spec in enumerate(body_specs):
        current_dof = spec["dof"]
        parent_indices[body_index] = spec["parent"]
        dof[body_index] = current_dof
        mass_indices[body_index] = spec["mass_index"]
        inertia_indices[body_index] = spec["inertia_indices"]
        com_indices[body_index] = spec["com_indices"]
        offset_indices[body_index] = spec["offset_indices"]

        if current_dof > 0:
            joint_types[body_index, :current_dof] = spec["joint_types"]
            joint_axes[body_index, :current_dof, :] = spec["joint_axes"]
            q_indices[body_index, :current_dof] = spec["q_indices"]
            qd_indices[body_index, :current_dof] = spec["qd_indices"]
            tau_lookup_indices[body_index, :current_dof] = np.where(
                spec["tau_indices"] >= 0,
                spec["tau_indices"],
                zero_tau_index,
            )

        if spec["ext_force_indices"] is not None:
            has_ext_force[body_index] = True
            ext_force_indices[body_index] = spec["ext_force_indices"]

        if spec["ext_torque_indices"] is not None:
            has_ext_torque[body_index] = True
            ext_torque_indices[body_index] = spec["ext_torque_indices"]

    return {
        "n_bodies": n_bodies,
        "n_qd": runtime_model["n_qd"],
        "n_tau": n_tau,
        "n_ext": n_ext,
        "max_dof": max_dof,
        "g_indices": jnp.asarray(runtime_model["g_indices"], dtype=jnp.int32),
        "parent_indices": jnp.asarray(parent_indices, dtype=jnp.int32),
        "dof": jnp.asarray(dof, dtype=jnp.int32),
        "joint_types": jnp.asarray(joint_types, dtype=jnp.int32),
        "joint_axes": jnp.asarray(joint_axes),
        "q_indices": jnp.asarray(q_indices, dtype=jnp.int32),
        "qd_indices": jnp.asarray(qd_indices, dtype=jnp.int32),
        "tau_lookup_indices": jnp.asarray(tau_lookup_indices, dtype=jnp.int32),
        "mass_indices": jnp.asarray(mass_indices, dtype=jnp.int32),
        "inertia_indices": jnp.asarray(inertia_indices, dtype=jnp.int32),
        "com_indices": jnp.asarray(com_indices, dtype=jnp.int32),
        "offset_indices": jnp.asarray(offset_indices, dtype=jnp.int32),
        "ext_force_indices": jnp.asarray(ext_force_indices, dtype=jnp.int32),
        "ext_torque_indices": jnp.asarray(ext_torque_indices, dtype=jnp.int32),
        "has_ext_force": jnp.asarray(has_ext_force),
        "has_ext_torque": jnp.asarray(has_ext_torque),
    }


def _inertia_matrix_from_vector(inertia_vec):
    i_xx, i_yy, i_zz, i_xy, i_xz, i_yz = inertia_vec
    return jnp.array(
        [
            [i_xx, i_xy, i_xz],
            [i_xy, i_yy, i_yz],
            [i_xz, i_yz, i_zz],
        ],
        dtype=inertia_vec.dtype,
    )


def _skew3(vec):
    x, y, z = vec[0], vec[1], vec[2]
    return jnp.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=vec.dtype,
    )


def _passive_rotation(axis, angle, dtype):
    axis_skew = _skew3(axis)
    eye = jnp.eye(3, dtype=dtype)
    return eye - jnp.sin(angle) * axis_skew + (1.0 - jnp.cos(angle)) * (axis_skew @ axis_skew)


def _body_inertia_blocks(mass, com, inertia_cm):
    com_skew = _skew3(com)
    inertia_ww = inertia_cm - mass * com_skew @ com_skew
    inertia_wv = mass * com_skew
    inertia_vw = -mass * com_skew
    inertia_vv = mass * jnp.eye(3, dtype=inertia_cm.dtype)
    return inertia_ww, inertia_wv, inertia_vw, inertia_vv


def _absolute_position(parent_index, translation_parent, abs_positions, abs_rotations):
    """This body's origin in the ground frame, for a contact callback.

    `translation_parent` is a parent-frame offset (that is what _transform_motion
    assumes), and abs_rotations[parent] is R(parent<-ground), so its transpose
    maps the offset out to ground. The root's offset is already a ground vector.

    Only ever called when a contact callback is present -- the recursions'
    body loops are unrolled at trace time, so guarding the call keeps this out
    of the graph entirely on the ordinary path.
    """
    if parent_index == -1:
        return translation_parent
    return abs_positions[parent_index] + abs_rotations[parent_index].T @ translation_parent


def _subtract_contact_wrenches(p_bias_list, abs_rotations, contact_forces,
                               contact_moments, contact_body_slots):
    """Fold contact wrenches into already-computed bias forces, in place.

    Applied after the kinematics sweep rather than inside it: contact needs every
    body's kinematics before it can evaluate any pair, and nothing between the
    sweep and the backward pass reads p_bias. Since bias = v x Iv - f_ext, an
    additional external wrench is simply another subtraction.

    Wrenches arrive in the ground frame with moments about each body's origin --
    what BaseContact returns -- and are rotated into the body frame here, exactly
    as the ext_forces read from the state vector are.
    """
    for body_index, slot in enumerate(contact_body_slots):
        if slot < 0:
            continue  # this body carries no contact geometry
        rotation = abs_rotations[body_index]
        wrench = jnp.vstack([
            (rotation @ contact_moments[slot])[:, None],
            (rotation @ contact_forces[slot])[:, None],
        ])
        p_bias_list[body_index] = p_bias_list[body_index] - wrench


def _transform_motion(rotation, translation, spatial_motion):
    angular = spatial_motion[0:3, 0]
    linear = spatial_motion[3:6, 0]
    angular_out = rotation @ angular
    linear_out = rotation @ (linear - jnp.cross(translation[:, 0], angular))
    return jnp.vstack([angular_out[:, None], linear_out[:, None]])


def _transform_force_transpose(rotation, translation, spatial_force):
    moment = spatial_force[0:3, 0]
    force = spatial_force[3:6, 0]
    force_out = rotation.T @ force
    moment_out = rotation.T @ moment + jnp.cross(translation[:, 0], force_out)
    return jnp.vstack([moment_out[:, None], force_out[:, None]])


def _apply_spatial_inertia(i_ww, i_wv, i_vw, i_vv, spatial_motion):
    angular = spatial_motion[0:3, 0]
    linear = spatial_motion[3:6, 0]
    momentum_angular = i_ww @ angular + i_wv @ linear
    momentum_linear = i_vw @ angular + i_vv @ linear
    return jnp.vstack([momentum_angular[:, None], momentum_linear[:, None]])


def _inertia_times_subspace(i_ww, i_wv, i_vw, i_vv, subspace):
    subspace_angular = subspace[0:3, :]
    subspace_linear = subspace[3:6, :]
    u_angular = i_ww @ subspace_angular + i_wv @ subspace_linear
    u_linear = i_vw @ subspace_angular + i_vv @ subspace_linear
    return jnp.vstack([u_angular, u_linear])


def _subtract_rank_update(i_ww, i_wv, i_vw, i_vv, term_common, u_term):
    term_angular = term_common[0:3, :]
    term_linear = term_common[3:6, :]
    u_angular = u_term[0:3, :]
    u_linear = u_term[3:6, :]
    return (
        i_ww - term_angular @ u_angular.T,
        i_wv - term_angular @ u_linear.T,
        i_vw - term_linear @ u_angular.T,
        i_vv - term_linear @ u_linear.T,
    )


def _transform_inertia_blocks(rotation, translation, i_ww, i_wv, i_vw, i_vv):
    translation_skew = _skew3(translation[:, 0])
    lower_left = -rotation @ translation_skew
    lower_left_t = translation_skew @ rotation.T

    tmp_ww = i_ww @ rotation + i_wv @ lower_left
    tmp_wv = i_wv @ rotation
    tmp_vw = i_vw @ rotation + i_vv @ lower_left
    tmp_vv = i_vv @ rotation

    return (
        rotation.T @ tmp_ww + lower_left_t @ tmp_vw,
        rotation.T @ tmp_wv + lower_left_t @ tmp_vv,
        rotation.T @ tmp_vw,
        rotation.T @ tmp_vv,
    )


def _spatial_cross_motion(lhs, rhs):
    lhs_angular = lhs[0:3, 0]
    lhs_linear = lhs[3:6, 0]
    rhs_angular = rhs[0:3, 0]
    rhs_linear = rhs[3:6, 0]
    return jnp.vstack(
        [
            jnp.cross(lhs_angular, rhs_angular)[:, None],
            (jnp.cross(lhs_angular, rhs_linear) + jnp.cross(lhs_linear, rhs_angular))[:, None],
        ]
    )


def _spatial_cross_force(spatial_motion, spatial_force):
    angular = spatial_motion[0:3, 0]
    linear = spatial_motion[3:6, 0]
    moment = spatial_force[0:3, 0]
    force = spatial_force[3:6, 0]
    return jnp.vstack(
        [
            (jnp.cross(angular, moment) + jnp.cross(linear, force))[:, None],
            jnp.cross(angular, force)[:, None],
        ]
    )


def _invert_2x2(matrix, dtype):
    a = matrix[0, 0]
    b = matrix[0, 1]
    c = matrix[1, 0]
    d = matrix[1, 1]
    determinant = a * d - b * c
    return (1.0 / determinant) * jnp.array([[d, -b], [-c, a]], dtype=dtype)


def _invert_3x3(matrix, dtype):
    a = matrix[0, 0]
    b = matrix[0, 1]
    c = matrix[0, 2]
    d = matrix[1, 0]
    e = matrix[1, 1]
    f = matrix[1, 2]
    g = matrix[2, 0]
    h = matrix[2, 1]
    i = matrix[2, 2]

    cofactor00 = e * i - f * h
    cofactor01 = -(d * i - f * g)
    cofactor02 = d * h - e * g
    cofactor10 = -(b * i - c * h)
    cofactor11 = a * i - c * g
    cofactor12 = -(a * h - b * g)
    cofactor20 = b * f - c * e
    cofactor21 = -(a * f - c * d)
    cofactor22 = a * e - b * d

    determinant = a * cofactor00 + b * cofactor01 + c * cofactor02
    adjugate = jnp.array(
        [
            [cofactor00, cofactor10, cofactor20],
            [cofactor01, cofactor11, cofactor21],
            [cofactor02, cofactor12, cofactor22],
        ],
        dtype=dtype,
    )
    return (1.0 / determinant) * adjugate


def _solve_articulated_system(d_matrix, rhs, dof, regularization, dtype):
    if dof == 0:
        return jnp.zeros((0, 0), dtype=dtype), jnp.zeros((0, 1), dtype=dtype)

    identity = jnp.eye(dof, dtype=dtype)
    regularized = d_matrix + regularization * identity
    if dof == 1:
        d_inv = jnp.array([[1.0 / regularized[0, 0]]], dtype=dtype)
    elif dof == 2:
        d_inv = _invert_2x2(regularized, dtype)
    elif dof == 3:
        d_inv = _invert_3x3(regularized, dtype)
    else:
        d_inv = jnp.linalg.solve(regularized, identity)
    return d_inv, rhs


def _reduce_articulated_body_0dof(i_ww, i_wv, i_vw, i_vv, articulated_bias, zeta, dtype):
    articulated_bias_reduced = articulated_bias + _apply_spatial_inertia(i_ww, i_wv, i_vw, i_vv, zeta)
    return {
        "rhs": jnp.zeros((0, 1), dtype=dtype),
        "d_inv": jnp.zeros((0, 0), dtype=dtype),
        "u_term": jnp.zeros((6, 0), dtype=dtype),
        "articulated_inertia": (i_ww, i_wv, i_vw, i_vv),
        "articulated_bias": articulated_bias_reduced,
    }


def _reduce_articulated_body_1dof(i_ww, i_wv, i_vw, i_vv, subspace, tau_body, articulated_bias, zeta, regularization, dtype):
    u_term = _inertia_times_subspace(i_ww, i_wv, i_vw, i_vv, subspace)
    d_scalar = jnp.dot(subspace[:, 0], u_term[:, 0]) + regularization
    rhs_scalar = tau_body[0, 0] - jnp.dot(subspace[:, 0], articulated_bias[:, 0])
    d_inv = jnp.array([[1.0 / d_scalar]], dtype=dtype)
    rhs = jnp.array([[rhs_scalar]], dtype=dtype)
    zeta_projection = jnp.dot(u_term[:, 0], zeta[:, 0])
    correction_scalar = (rhs_scalar - zeta_projection) / d_scalar
    rank_update = u_term * d_inv[0, 0]
    articulated_inertia_reduced = _subtract_rank_update(i_ww, i_wv, i_vw, i_vv, rank_update, u_term)
    articulated_bias_reduced = (
        articulated_bias
        + _apply_spatial_inertia(i_ww, i_wv, i_vw, i_vv, zeta)
        + u_term * correction_scalar
    )
    return {
        "rhs": rhs,
        "d_inv": d_inv,
        "u_term": u_term,
        "articulated_inertia": articulated_inertia_reduced,
        "articulated_bias": articulated_bias_reduced,
    }


def _reduce_articulated_body_2dof(i_ww, i_wv, i_vw, i_vv, subspace, tau_body, articulated_bias, zeta, regularization, dtype):
    u_term = _inertia_times_subspace(i_ww, i_wv, i_vw, i_vv, subspace)
    d_matrix = subspace.T @ u_term + regularization * jnp.eye(2, dtype=dtype)
    rhs = tau_body - subspace.T @ articulated_bias
    d_inv = _invert_2x2(d_matrix, dtype)
    rank_update = u_term @ d_inv
    articulated_inertia_reduced = _subtract_rank_update(i_ww, i_wv, i_vw, i_vv, rank_update, u_term)
    articulated_bias_reduced = (
        articulated_bias
        + _apply_spatial_inertia(i_ww, i_wv, i_vw, i_vv, zeta)
        + u_term @ (d_inv @ (rhs - u_term.T @ zeta))
    )
    return {
        "rhs": rhs,
        "d_inv": d_inv,
        "u_term": u_term,
        "articulated_inertia": articulated_inertia_reduced,
        "articulated_bias": articulated_bias_reduced,
    }


def _reduce_articulated_body_3dof(i_ww, i_wv, i_vw, i_vv, subspace, tau_body, articulated_bias, zeta, regularization, dtype):
    u_term = _inertia_times_subspace(i_ww, i_wv, i_vw, i_vv, subspace)
    d_matrix = subspace.T @ u_term + regularization * jnp.eye(3, dtype=dtype)
    rhs = tau_body - subspace.T @ articulated_bias
    d_inv = _invert_3x3(d_matrix, dtype)
    rank_update = u_term @ d_inv
    articulated_inertia_reduced = _subtract_rank_update(i_ww, i_wv, i_vw, i_vv, rank_update, u_term)
    articulated_bias_reduced = (
        articulated_bias
        + _apply_spatial_inertia(i_ww, i_wv, i_vw, i_vv, zeta)
        + u_term @ (d_inv @ (rhs - u_term.T @ zeta))
    )
    return {
        "rhs": rhs,
        "d_inv": d_inv,
        "u_term": u_term,
        "articulated_inertia": articulated_inertia_reduced,
        "articulated_bias": articulated_bias_reduced,
    }


def _reduce_articulated_body_generic(i_ww, i_wv, i_vw, i_vv, subspace, tau_body, articulated_bias, zeta, dof, regularization, dtype):
    u_term = _inertia_times_subspace(i_ww, i_wv, i_vw, i_vv, subspace)
    d_matrix = subspace.T @ u_term
    rhs = tau_body - subspace.T @ articulated_bias
    d_inv, rhs = _solve_articulated_system(d_matrix, rhs, dof, regularization, dtype)
    rank_update = u_term @ d_inv
    articulated_inertia_reduced = _subtract_rank_update(i_ww, i_wv, i_vw, i_vv, rank_update, u_term)
    articulated_bias_reduced = (
        articulated_bias
        + _apply_spatial_inertia(i_ww, i_wv, i_vw, i_vv, zeta)
        + u_term @ (d_inv @ (rhs - u_term.T @ zeta))
    )
    return {
        "rhs": rhs,
        "d_inv": d_inv,
        "u_term": u_term,
        "articulated_inertia": articulated_inertia_reduced,
        "articulated_bias": articulated_bias_reduced,
    }


def get_aba_jax_model(model, *, regularization=DEFAULT_ABA_REGULARIZATION, gravity_sign=-1.0,
                      ext_force_callback=None, contact_callback=None, contact_body_slots=None):
    """Return a pure-JAX joint-acceleration kernel for the model.

    contact_callback / contact_body_slots: as in get_rnea_jax_model -- ground
    contact computed from this recursion's own kinematics instead of being
    passed in through ext_forces.

    Note the callback is applied in BOTH the ABA sweep and the RNEA residual
    that the custom JVP differentiates. They have to agree: the tangent solves
    M dqdd = -dr/dtheta with r the RNEA residual, so contact present in one and
    absent from the other would give a derivative that silently disagrees with
    its own primal. It is deliberately NOT applied inside _apply_M_inv, which is
    a pure inertia solve where a configuration-dependent external force would be
    wrong."""
    if jax is None:
        raise ImportError("JAX is required for get_aba_jax_model")
    if regularization < 0.0:
        raise ValueError("regularization must be non-negative")
    if contact_callback is not None and contact_body_slots is None:
        raise ValueError("contact_callback requires contact_body_slots")
    _reject_driven_joints(model)

    runtime_model = _build_runtime_model(model)
    body_specs = runtime_model["body_specs"]
    g_indices = jnp.asarray(runtime_model["g_indices"], dtype=jnp.int32)
    n_qd = runtime_model["n_qd"]
    n_tau = runtime_model["n_tau"]
    n_ext = runtime_model["n_ext"]

    # Precompute static index map: for each qd slot, which tau_ctrl index supplies the torque?
    # Unactuated joints map to n_tau (the zero-pad slot in tau_pad = [tau_ctrl | 0]).
    _tau_to_qd_np = np.full(runtime_model["n_qd"], runtime_model["n_tau"], dtype=np.int32)
    for _spec in runtime_model["body_specs"]:
        _tau_lup = np.where(
            np.asarray(_spec["tau_indices"]) >= 0,
            np.asarray(_spec["tau_indices"]),
            runtime_model["n_tau"],
        )
        for _ji, _qdi in enumerate(np.asarray(_spec["qd_indices"])):
            _tau_to_qd_np[_qdi] = _tau_lup[_ji]
    _tau_to_qd_map = jnp.asarray(_tau_to_qd_np, dtype=jnp.int32)

    def _run_aba_core(q, qd, tau_full, ext_forces_conc, constants, with_contact=True):
        """
        Core ABA body loops — ext forces already resolved (no callback), returns qdd.
        Used by _run_aba_impl (full dynamics) and _apply_M_inv (pure inertia solve).

        with_contact=False suppresses the contact callback. _apply_M_inv needs
        that: it applies M^-1 to a vector, and contact force depends on
        configuration, so including it would make the "mass matrix" solve
        something other than a mass matrix solve.
        """
        use_contact = with_contact and contact_callback is not None
        float_dtype = q.dtype
        zero_vec3 = jnp.zeros((3,), dtype=float_dtype)
        zero_spatial = jnp.zeros((6, 1), dtype=float_dtype)
        identity3 = jnp.eye(3, dtype=float_dtype)

        q_pad = jnp.concatenate([q, jnp.zeros((1,), dtype=float_dtype)])
        qd_pad = jnp.concatenate([qd, jnp.zeros((1,), dtype=float_dtype)])
        tau_pad = jnp.concatenate([tau_full, jnp.zeros((1,), dtype=float_dtype)])
        ext_pad = jnp.concatenate([ext_forces_conc[:n_ext], jnp.zeros((1,), dtype=float_dtype)])

        v_list = []
        c_list = []
        p_list = []
        rotation_list = []
        translation_list = []
        subspace_list = []
        tau_list = []
        abs_rotation_list = []
        abs_position_list = []  # only populated when contact needs it
        i_ww_list = []
        i_wv_list = []
        i_vw_list = []
        i_vv_list = []

        for body_index, body_spec in enumerate(body_specs):
            dof = body_spec["dof"]
            # A driven joint's motion is a polynomial in its driver's coordinate;
            # a free joint's polynomial is the identity, so this is one code path.
            _poly = jnp.asarray(body_spec["joint_polys"], dtype=float_dtype)
            _q_drv = q_pad[jnp.asarray(body_spec["q_indices"], dtype=jnp.int32)]
            _qd_drv = qd_pad[jnp.asarray(body_spec["qd_indices"], dtype=jnp.int32)]
            q_body, _dpoly, _ddpoly = _poly_and_derivatives(_poly, _q_drv)
            qd_body = _dpoly * _qd_drv
            tau_body = tau_pad[jnp.asarray(body_spec["qd_indices"], dtype=jnp.int32)][:, None]
            mass = constants[body_spec["mass_index"]]
            inertia_cm = _inertia_matrix_from_vector(constants[jnp.asarray(body_spec["inertia_indices"], dtype=jnp.int32)])
            com = constants[jnp.asarray(body_spec["com_indices"], dtype=jnp.int32)]
            translation_parent = constants[jnp.asarray(body_spec["offset_indices"], dtype=jnp.int32)]
            axes = jnp.asarray(body_spec["joint_axes"], dtype=float_dtype)
            joint_type_row = body_spec["joint_types"]

            # See the matching comment in the RNEA sweeps: start from the joint
            # frame's fixed rotation, not identity.
            local_rotation = jnp.asarray(body_spec["fixed_rotation"], dtype=float_dtype)
            hinge_rotations = []
            for joint_index in range(dof):
                joint_type = joint_type_row[joint_index]
                axis = axes[joint_index]
                if joint_type == SLIDE_JOINT:
                    # `translation_parent` is a parent-frame quantity (that is what
                    # _transform_motion assumes), but a slide axis is expressed in the
                    # joint frame -- rotate it back out before adding.
                    axis_in_parent = jnp.asarray(
                        body_spec["fixed_rotation"], dtype=float_dtype).T @ axis
                    translation_parent = translation_parent + axis_in_parent * q_body[joint_index]
                    hinge_rotations.append(identity3)
                elif joint_type == HINGE_JOINT:
                    passive_rotation = _passive_rotation(axis, q_body[joint_index], float_dtype)
                    local_rotation = passive_rotation @ local_rotation
                    hinge_rotations.append(passive_rotation)
                else:
                    hinge_rotations.append(identity3)

            hinge_axes_in_body = [zero_vec3 for _ in range(dof)]
            suffix_rotation = identity3
            for reverse_index in range(dof - 1, -1, -1):
                if joint_type_row[reverse_index] == HINGE_JOINT:
                    hinge_axes_in_body[reverse_index] = suffix_rotation @ axes[reverse_index]
                    suffix_rotation = suffix_rotation @ hinge_rotations[reverse_index]

            subspace_columns = []
            v_joint = zero_spatial
            c_joint = zero_spatial
            v_previous = zero_spatial
            for joint_index in range(dof):
                joint_type = joint_type_row[joint_index]
                if joint_type == HINGE_JOINT:
                    column = jnp.vstack([hinge_axes_in_body[joint_index][:, None], jnp.zeros((3, 1), dtype=float_dtype)])
                elif joint_type == SLIDE_JOINT:
                    # The slide axis is a joint-frame quantity, but this column
                    # must be expressed in the body frame. `local_rotation` maps
                    # parent -> body (it already contains `fixed_rotation`), so
                    # rotate the axis out to the parent first; feeding it the
                    # joint-frame axis directly applies the fixed rotation twice.
                    # Invisible unless a joint has BOTH a rotated frame and a slide
                    # -- see the `custom_multiaxis` validation model.
                    axis_body = local_rotation @ (
                        jnp.asarray(body_spec["fixed_rotation"], dtype=float_dtype).T
                        @ axes[joint_index])
                    column = jnp.vstack([jnp.zeros((3, 1), dtype=float_dtype), axis_body[:, None]])
                else:
                    column = jnp.zeros((6, 1), dtype=float_dtype)
                subspace_columns.append(column)

            # Accumulate the velocity-product bias along the *physical* chain, not
            # the order the axes happen to be declared in. biosym places a body's
            # origin with its slides and only then applies its hinges (see
            # build_reference_frames in model.py), so every slide sits closer to the
            # parent than every hinge regardless of listing order. OpenSim's
            # SpatialTransform declares rotations first, so list order is the
            # reverse of the physical one, and c_joint comes out wrong for any joint
            # carrying both -- a walker knee, or ground_pelvis with a rotated frame.
            chain_order = (
                [k for k in range(dof) if joint_type_row[k] == SLIDE_JOINT]
                + [k for k in range(dof) if joint_type_row[k] != SLIDE_JOINT]
            )
            for joint_index in chain_order:
                v_k = subspace_columns[joint_index] * qd_body[joint_index]
                c_joint = c_joint + _spatial_cross_motion(v_previous, v_k)
                v_joint = v_joint + v_k
                v_previous = v_previous + v_k

            subspace = jnp.concatenate(subspace_columns, axis=1) if dof > 0 else jnp.zeros((6, 0), dtype=float_dtype)

            parent_index = body_spec["parent"]
            if parent_index == -1:
                v_parent = zero_spatial
                absolute_rotation = local_rotation
            else:
                v_parent = v_list[parent_index]
                absolute_rotation = local_rotation @ abs_rotation_list[parent_index]

            if use_contact:
                abs_position_list.append(_absolute_position(
                    parent_index, translation_parent, abs_position_list, abs_rotation_list))

            translation_col = translation_parent[:, None]
            v_body = _transform_motion(local_rotation, translation_col, v_parent) + v_joint
            c_body = c_joint + _spatial_cross_motion(v_body, v_joint)

            if body_spec["ext_force_indices"] is None:
                ext_force_ground = zero_vec3
            else:
                ext_force_ground = ext_pad[jnp.asarray(body_spec["ext_force_indices"], dtype=jnp.int32)]

            if body_spec["ext_torque_indices"] is None:
                ext_torque_ground = zero_vec3
            else:
                ext_torque_ground = ext_pad[jnp.asarray(body_spec["ext_torque_indices"], dtype=jnp.int32)]

            ext_force_body = absolute_rotation @ ext_force_ground
            ext_torque_body = absolute_rotation @ ext_torque_ground
            ext_spatial = jnp.vstack([ext_torque_body[:, None], ext_force_body[:, None]])

            i_ww, i_wv, i_vw, i_vv = _body_inertia_blocks(mass, com, inertia_cm)
            momentum = _apply_spatial_inertia(i_ww, i_wv, i_vw, i_vv, v_body)
            bias_force = _spatial_cross_force(v_body, momentum) - ext_spatial

            v_list.append(v_body)
            c_list.append(c_body)
            p_list.append(bias_force)
            rotation_list.append(local_rotation)
            translation_list.append(translation_col)
            subspace_list.append(subspace)
            tau_list.append(tau_body)
            abs_rotation_list.append(absolute_rotation)
            i_ww_list.append(i_ww)
            i_wv_list.append(i_wv)
            i_vw_list.append(i_vw)
            i_vv_list.append(i_vv)

        # ── Contact, from the kinematics just computed (see _run_rnea_impl) ──
        if use_contact:
            _subtract_contact_wrenches(
                p_list, abs_rotation_list,
                *contact_callback(abs_rotation_list, abs_position_list, v_list, constants),
                contact_body_slots)

        u_list = [None] * len(body_specs)
        d_inv_list = [None] * len(body_specs)
        u_term_list = [None] * len(body_specs)

        for reverse_index in range(len(body_specs) - 1, -1, -1):
            body_spec = body_specs[reverse_index]
            subspace = subspace_list[reverse_index]
            tau_body = tau_list[reverse_index]
            articulated_bias = p_list[reverse_index]
            zeta = c_list[reverse_index]

            i_ww = i_ww_list[reverse_index]
            i_wv = i_wv_list[reverse_index]
            i_vw = i_vw_list[reverse_index]
            i_vv = i_vv_list[reverse_index]

            dof = body_spec["dof"]
            if dof == 0:
                reduced = _reduce_articulated_body_0dof(i_ww, i_wv, i_vw, i_vv, articulated_bias, zeta, float_dtype)
            elif dof == 1:
                reduced = _reduce_articulated_body_1dof(
                    i_ww,
                    i_wv,
                    i_vw,
                    i_vv,
                    subspace,
                    tau_body,
                    articulated_bias,
                    zeta,
                    regularization,
                    float_dtype,
                )
            elif dof == 2:
                reduced = _reduce_articulated_body_2dof(
                    i_ww,
                    i_wv,
                    i_vw,
                    i_vv,
                    subspace,
                    tau_body,
                    articulated_bias,
                    zeta,
                    regularization,
                    float_dtype,
                )
            elif dof == 3:
                reduced = _reduce_articulated_body_3dof(
                    i_ww,
                    i_wv,
                    i_vw,
                    i_vv,
                    subspace,
                    tau_body,
                    articulated_bias,
                    zeta,
                    regularization,
                    float_dtype,
                )
            else:
                reduced = _reduce_articulated_body_generic(
                    i_ww,
                    i_wv,
                    i_vw,
                    i_vv,
                    subspace,
                    tau_body,
                    articulated_bias,
                    zeta,
                    dof,
                    regularization,
                    float_dtype,
                )

            rhs = reduced["rhs"]
            d_inv = reduced["d_inv"]
            u_term = reduced["u_term"]
            articulated_inertia_reduced = reduced["articulated_inertia"]
            articulated_bias_reduced = reduced["articulated_bias"]

            p_list[reverse_index] = articulated_bias_reduced
            u_list[reverse_index] = rhs
            d_inv_list[reverse_index] = d_inv
            u_term_list[reverse_index] = u_term
            i_ww_list[reverse_index] = articulated_inertia_reduced[0]
            i_wv_list[reverse_index] = articulated_inertia_reduced[1]
            i_vw_list[reverse_index] = articulated_inertia_reduced[2]
            i_vv_list[reverse_index] = articulated_inertia_reduced[3]

            parent_index = body_spec["parent"]
            if parent_index != -1:
                transformed_inertia = _transform_inertia_blocks(
                    rotation_list[reverse_index],
                    translation_list[reverse_index],
                    *articulated_inertia_reduced,
                )
                transformed_bias = _transform_force_transpose(
                    rotation_list[reverse_index],
                    translation_list[reverse_index],
                    articulated_bias_reduced,
                )
                p_list[parent_index] = p_list[parent_index] + transformed_bias
                i_ww_list[parent_index] = i_ww_list[parent_index] + transformed_inertia[0]
                i_wv_list[parent_index] = i_wv_list[parent_index] + transformed_inertia[1]
                i_vw_list[parent_index] = i_vw_list[parent_index] + transformed_inertia[2]
                i_vv_list[parent_index] = i_vv_list[parent_index] + transformed_inertia[3]

        a_ground = jnp.vstack([jnp.zeros((3, 1), dtype=float_dtype), gravity_sign * constants[g_indices][:, None]])
        accelerations = jnp.zeros((n_qd,), dtype=float_dtype)
        a_list = []
        for body_index, body_spec in enumerate(body_specs):
            parent_index = body_spec["parent"]
            parent_acceleration = a_ground if parent_index == -1 else a_list[parent_index]
            a_body = _transform_motion(rotation_list[body_index], translation_list[body_index], parent_acceleration) + c_list[body_index]
            qdd = d_inv_list[body_index] @ (u_list[body_index] - u_term_list[body_index].T @ a_body)
            a_body = a_body + subspace_list[body_index] @ qdd
            a_list.append(a_body)
            for joint_index, qd_index in enumerate(body_spec["qd_indices"]):
                accelerations = accelerations.at[qd_index].set(qdd[joint_index, 0])

        return accelerations

    @jit
    def _run_aba_impl(q, qd, tau_ctrl, ext_input, constants):
        """ABA forward dynamics — resolves ext forces via callback if set, then calls core."""
        if ext_force_callback is not None:
            ext_forces_conc = ext_force_callback(q, qd, constants, ext_input)
        else:
            ext_forces_conc = ext_input
        tau_pad = jnp.concatenate([tau_ctrl[:n_tau], jnp.zeros((1,), dtype=q.dtype)])
        tau_full = tau_pad[_tau_to_qd_map]
        return _run_aba_core(q, qd, tau_full, ext_forces_conc, constants)

    def _run_rnea_impl(q, qd, qdd, ext_forces_conc, constants):
        """
        Recursive Newton-Euler Algorithm (RNEA) — pure-JAX inverse dynamics.

        Returns tau_req = M(q,c) qdd + C(q,qd,c) + g(q,c) - J(q)^T f_ext.

        Three recursive sweeps — no matrix inverses, no articulated-inertia accumulation,
        and no dependence on model.run["mass_matrix"] or model.run["forcing"].
        """
        float_dtype = q.dtype
        zero_vec3 = jnp.zeros((3,), dtype=float_dtype)
        zero_spatial = jnp.zeros((6, 1), dtype=float_dtype)
        identity3 = jnp.eye(3, dtype=float_dtype)

        q_pad   = jnp.concatenate([q,   jnp.zeros((1,), dtype=float_dtype)])
        qd_pad  = jnp.concatenate([qd,  jnp.zeros((1,), dtype=float_dtype)])
        qdd_pad = jnp.concatenate([qdd, jnp.zeros((1,), dtype=float_dtype)])
        ext_pad = jnp.concatenate([ext_forces_conc[:n_ext], jnp.zeros((1,), dtype=float_dtype)])

        # ── Pass 1: Forward kinematics (same structure as ABA) ───────────────
        dpoly_list        = []  # p'(q_driver) per joint, the driven-joint Jacobian
        ddpoly_list       = []  # p''(q_driver), for the acceleration chain rule
        qd_driver_list    = []
        v_list            = []
        c_list            = []
        p_bias_list       = []  # v_i × (I_i v_i) − f_ext_i  (body inertia, NOT articulated)
        rotation_list     = []
        translation_list  = []
        subspace_list     = []
        abs_rotation_list = []
        abs_position_list = []  # only populated when contact needs it
        Ibody_ww_list     = []
        Ibody_wv_list     = []
        Ibody_vw_list     = []
        Ibody_vv_list     = []

        for body_index, body_spec in enumerate(body_specs):
            dof = body_spec["dof"]
            # See the ABA sweep: driven joints map through their driver's coordinate.
            _poly   = jnp.asarray(body_spec["joint_polys"], dtype=float_dtype)
            _q_drv  = q_pad[jnp.asarray(body_spec["q_indices"],   dtype=jnp.int32)]
            _qd_drv = qd_pad[jnp.asarray(body_spec["qd_indices"], dtype=jnp.int32)]
            q_body, _dpoly, _ddpoly = _poly_and_derivatives(_poly, _q_drv)
            qd_body = _dpoly * _qd_drv
            # Pass 2 needs the Jacobian and its derivative again, for the
            # acceleration chain rule and for projecting tau back onto the driver.
            dpoly_list.append(_dpoly)
            ddpoly_list.append(_ddpoly)
            qd_driver_list.append(_qd_drv)
            mass       = constants[body_spec["mass_index"]]
            inertia_cm = _inertia_matrix_from_vector(constants[jnp.asarray(body_spec["inertia_indices"], dtype=jnp.int32)])
            com        = constants[jnp.asarray(body_spec["com_indices"],    dtype=jnp.int32)]
            translation_parent = constants[jnp.asarray(body_spec["offset_indices"], dtype=jnp.int32)]
            axes           = jnp.asarray(body_spec["joint_axes"],  dtype=float_dtype)
            joint_type_row = body_spec["joint_types"]

            # Start from the joint frame's fixed rotation rather than identity: each
            # hinge left-multiplies, giving R_child<-parent = R_jn ... R_j1 R_fixed,
            # i.e. the joint rotations act on axes already expressed in the joint
            # frame. Identity here silently mislocates every descendant of a rotated
            # joint frame.
            local_rotation  = jnp.asarray(body_spec["fixed_rotation"], dtype=float_dtype)
            hinge_rotations = []
            for joint_index in range(dof):
                joint_type = joint_type_row[joint_index]
                axis = axes[joint_index]
                if joint_type == SLIDE_JOINT:
                    # `translation_parent` is a parent-frame quantity (that is what
                    # _transform_motion assumes), but a slide axis is expressed in the
                    # joint frame -- rotate it back out before adding.
                    axis_in_parent = jnp.asarray(
                        body_spec["fixed_rotation"], dtype=float_dtype).T @ axis
                    translation_parent = translation_parent + axis_in_parent * q_body[joint_index]
                    hinge_rotations.append(identity3)
                elif joint_type == HINGE_JOINT:
                    passive_rotation = _passive_rotation(axis, q_body[joint_index], float_dtype)
                    local_rotation   = passive_rotation @ local_rotation
                    hinge_rotations.append(passive_rotation)
                else:
                    hinge_rotations.append(identity3)

            hinge_axes_in_body = [zero_vec3 for _ in range(dof)]
            suffix_rotation    = identity3
            for rev in range(dof - 1, -1, -1):
                if joint_type_row[rev] == HINGE_JOINT:
                    hinge_axes_in_body[rev] = suffix_rotation @ axes[rev]
                    suffix_rotation = suffix_rotation @ hinge_rotations[rev]

            subspace_columns = []
            v_joint    = zero_spatial
            c_joint    = zero_spatial
            v_previous = zero_spatial
            for joint_index in range(dof):
                joint_type = joint_type_row[joint_index]
                if joint_type == HINGE_JOINT:
                    column = jnp.vstack([hinge_axes_in_body[joint_index][:, None], jnp.zeros((3, 1), dtype=float_dtype)])
                elif joint_type == SLIDE_JOINT:
                    # The slide axis is a joint-frame quantity, but this column
                    # must be expressed in the body frame. `local_rotation` maps
                    # parent -> body (it already contains `fixed_rotation`), so
                    # rotate the axis out to the parent first; feeding it the
                    # joint-frame axis directly applies the fixed rotation twice.
                    # Invisible unless a joint has BOTH a rotated frame and a slide
                    # -- see the `custom_multiaxis` validation model.
                    axis_body = local_rotation @ (
                        jnp.asarray(body_spec["fixed_rotation"], dtype=float_dtype).T
                        @ axes[joint_index])
                    column    = jnp.vstack([jnp.zeros((3, 1), dtype=float_dtype), axis_body[:, None]])
                else:
                    column = jnp.zeros((6, 1), dtype=float_dtype)
                subspace_columns.append(column)

            # Accumulate the velocity-product bias along the *physical* chain, not
            # the order the axes happen to be declared in. biosym places a body's
            # origin with its slides and only then applies its hinges (see
            # build_reference_frames in model.py), so every slide sits closer to the
            # parent than every hinge regardless of listing order. OpenSim's
            # SpatialTransform declares rotations first, so list order is the
            # reverse of the physical one, and c_joint comes out wrong for any joint
            # carrying both -- a walker knee, or ground_pelvis with a rotated frame.
            chain_order = (
                [k for k in range(dof) if joint_type_row[k] == SLIDE_JOINT]
                + [k for k in range(dof) if joint_type_row[k] != SLIDE_JOINT]
            )
            for joint_index in chain_order:
                v_k = subspace_columns[joint_index] * qd_body[joint_index]
                c_joint = c_joint + _spatial_cross_motion(v_previous, v_k)
                v_joint = v_joint + v_k
                v_previous = v_previous + v_k

            subspace = jnp.concatenate(subspace_columns, axis=1) if dof > 0 else jnp.zeros((6, 0), dtype=float_dtype)

            parent_index = body_spec["parent"]
            if parent_index == -1:
                v_parent          = zero_spatial
                absolute_rotation = local_rotation
            else:
                v_parent          = v_list[parent_index]
                absolute_rotation = local_rotation @ abs_rotation_list[parent_index]

            if contact_callback is not None:
                abs_position_list.append(_absolute_position(
                    parent_index, translation_parent, abs_position_list, abs_rotation_list))

            translation_col = translation_parent[:, None]
            v_body = _transform_motion(local_rotation, translation_col, v_parent) + v_joint
            c_body = c_joint + _spatial_cross_motion(v_body, v_joint)

            if body_spec["ext_force_indices"] is None:
                ext_force_ground = zero_vec3
            else:
                ext_force_ground = ext_pad[jnp.asarray(body_spec["ext_force_indices"], dtype=jnp.int32)]

            if body_spec["ext_torque_indices"] is None:
                ext_torque_ground = zero_vec3
            else:
                ext_torque_ground = ext_pad[jnp.asarray(body_spec["ext_torque_indices"], dtype=jnp.int32)]

            ext_force_body  = absolute_rotation @ ext_force_ground
            ext_torque_body = absolute_rotation @ ext_torque_ground
            ext_spatial = jnp.vstack([ext_torque_body[:, None], ext_force_body[:, None]])

            i_ww, i_wv, i_vw, i_vv = _body_inertia_blocks(mass, com, inertia_cm)
            momentum   = _apply_spatial_inertia(i_ww, i_wv, i_vw, i_vv, v_body)
            bias_force = _spatial_cross_force(v_body, momentum) - ext_spatial

            v_list.append(v_body)
            c_list.append(c_body)
            p_bias_list.append(bias_force)  # v_i × (I_i v_i) - f_ext_i
            rotation_list.append(local_rotation)
            translation_list.append(translation_col)
            subspace_list.append(subspace)
            abs_rotation_list.append(absolute_rotation)
            Ibody_ww_list.append(i_ww)
            Ibody_wv_list.append(i_wv)
            Ibody_vw_list.append(i_vw)
            Ibody_vv_list.append(i_vv)

        # ── Contact, from the kinematics just computed ───────────────────────
        # Must mirror _run_aba_core exactly: this residual is what the custom
        # JVP differentiates, so contact here and there have to be the same
        # force or the tangent disagrees with its own primal.
        if contact_callback is not None:
            _subtract_contact_wrenches(
                p_bias_list, abs_rotation_list,
                *contact_callback(abs_rotation_list, abs_position_list, v_list, constants),
                contact_body_slots)

        # ── Pass 2: Forward accelerations with prescribed q̈ ──────────────────
        a_ground = jnp.vstack([jnp.zeros((3, 1), dtype=float_dtype), gravity_sign * constants[g_indices][:, None]])
        a_list = []
        for body_index, body_spec in enumerate(body_specs):
            parent_index = body_spec["parent"]
            parent_accel = a_ground if parent_index == -1 else a_list[parent_index]
            # Chain rule to second order: theta'' = p'(q) qdd + p''(q) qd^2.
            # Omitting this leaves gravity and Coriolis correct (they never touch
            # qdd) while silently corrupting the inertial term. The p'' term is
            # zero for an affine map, which is how it stayed hidden.
            _qdd_drv = qdd_pad[jnp.asarray(body_spec["qd_indices"], dtype=jnp.int32)]
            qdd_body = (dpoly_list[body_index] * _qdd_drv
                        + ddpoly_list[body_index] * qd_driver_list[body_index] ** 2)[:, None]
            a_body = (
                _transform_motion(rotation_list[body_index], translation_list[body_index], parent_accel)
                + c_list[body_index]
                + subspace_list[body_index] @ qdd_body
            )
            a_list.append(a_body)

        # ── Pass 3: Backward Newton-Euler force accumulation ─────────────────
        # f_i = I_i · a_i + v_i × (I_i · v_i) − f_ext_i
        #      = I_i · a_i + p_bias_list[i]
        f_list = [
            _apply_spatial_inertia(Ibody_ww_list[i], Ibody_wv_list[i], Ibody_vw_list[i], Ibody_vv_list[i], a_list[i])
            + p_bias_list[i]
            for i in range(len(body_specs))
        ]

        tau_rnea = jnp.zeros((n_qd,), dtype=float_dtype)
        for body_index in range(len(body_specs) - 1, -1, -1):
            body_spec = body_specs[body_index]
            f_i = f_list[body_index]
            # τ_i = S_i^T · f_i   (project spatial force to joint torques)
            tau_i = subspace_list[body_index].T @ f_i      # shape (dof, 1)
            # Accumulate rather than assign: a driven joint's qd_index points at its
            # *driver's* coordinate, and its generalized force reaches that
            # coordinate through the same Jacobian its motion does --
            # dtheta_j/dq_driver = p'(q_driver). That is a function of the state,
            # not a constant, so it is read from pass 1 rather than baked in.
            # Free joints have p' = 1 and each own a unique index, and tau_rnea
            # starts at zero, so adding is equivalent to setting and order does
            # not matter.
            _jacobian = dpoly_list[body_index]
            for joint_index, qd_index in enumerate(body_spec["qd_indices"]):
                tau_rnea = tau_rnea.at[qd_index].add(
                    _jacobian[joint_index] * tau_i[joint_index, 0])
            # Propagate spatial force to parent
            parent_index = body_spec["parent"]
            if parent_index != -1:
                f_list[parent_index] = f_list[parent_index] + _transform_force_transpose(
                    rotation_list[body_index], translation_list[body_index], f_i
                )

        return tau_rnea

    def _apply_M_inv(q, v, consts):
        """
        Apply M(q,c)^{-1} to vector v in O(n) using ABA as a linear solve.

        With qd=0 (C=0), tau=v, ext=0, and gravity disabled, ABA reduces to:
            qdd = M(q,c)^{-1} · v
        Uses _run_aba_core directly (no ext_force_callback) for a pure inertia solve.
        """
        float_dtype = q.dtype
        consts_jax  = jnp.asarray(consts)          # ensure JAX array (.at not available on np.ndarray)
        consts_no_g = consts_jax.at[g_indices].set(0.0)
        zeros_qd    = jnp.zeros((n_qd,), dtype=float_dtype)
        zeros_ext   = jnp.zeros((n_ext,), dtype=float_dtype)
        # with_contact=False: this is M^-1 applied to a vector, so every force
        # term must be off. Contact is configuration-dependent, not inertial,
        # and including it here would silently make the JVP's linear solve use
        # something that is not the mass matrix.
        return _run_aba_core(q, zeros_qd, v, zeros_ext, consts_no_g, with_contact=False)

    @jax.custom_jvp
    def run_aba(q, qd, tau_ctrl, ext_input, constants):
        return _run_aba_impl(q, qd, tau_ctrl, ext_input, constants)

    @run_aba.defjvp
    def run_aba_jvp(primals, tangents):
        q_val, qd_val, tau_val, ext_input_val, consts_val = primals
        dq_val, dqd_val, dtau_val, dext_input_val, dconsts_val = tangents

        # ① Primal acceleration (ABA, unchanged)
        qdd_val = run_aba(q_val, qd_val, tau_val, ext_input_val, consts_val)

        # ② EOM residual tangent via RNEA — no model.run["mass_matrix"/"forcing"]
        #
        #    r(θ; q̈_fixed) = RNEA(q, q̇, q̈_fixed, ext, c) − τ  =  0  at ABA solution.
        #    ∂r/∂θ · dθ is the IFT tangent driver: M · dq̈ = −∂r/∂θ · dθ
        def rnea_residual(q_, qd_, tau_, ext_input_, consts_):
            if ext_force_callback is not None:
                ext_conc = ext_force_callback(q_, qd_, consts_, ext_input_)
            else:
                ext_conc = ext_input_
            tau_pad = jnp.concatenate([tau_[:n_tau], jnp.zeros((1,), dtype=q_.dtype)])
            return _run_rnea_impl(q_, qd_, qdd_val, ext_conc, consts_) - tau_pad[_tau_to_qd_map]

        _, dr = jax.jvp(
            rnea_residual,
            (q_val, qd_val, tau_val, ext_input_val, consts_val),
            (dq_val, dqd_val, dtau_val, dext_input_val, dconsts_val),
        )

        # ③ Solve  M · dq̈ = −∂r/∂θ · dθ  via ABA as an O(n) linear solve
        dqdd_val = _apply_M_inv(q_val, -dr, consts_val)

        return qdd_val, dqdd_val

    run_aba.undecorated = _run_aba_impl
    return run_aba


def get_aba_biosym(model, *, regularization=DEFAULT_ABA_REGULARIZATION, gravity_sign=-1.0,
                   fuse_contact=False):
    """Return a biosym-compatible ABA function.

    With `fuse_contact=True` ground contact is computed inside the recursion,
    from its own kinematics, and added to whatever `states.ext_forces` carries --
    so a forward simulation need not evaluate the contact model separately and
    feed it back in.
    """
    contact_callback, contact_body_slots = (
        build_contact_hook(model) if fuse_contact else (None, None))
    aba_fn = get_aba_jax_model(model, regularization=regularization, gravity_sign=gravity_sign,
                               contact_callback=contact_callback,
                               contact_body_slots=contact_body_slots)
    _n_ext = model.ext_forces.n + model.ext_torques.n

    def aba_biosym(states, constants, model):
        q = states.q
        qd = states.qd
        tau = states.tau

        # Concatenate forces and torques
        if states.ext_forces is not None and states.ext_torques is not None:
            ext_forces = jnp.concatenate([states.ext_forces, states.ext_torques], axis=-1)
        elif states.ext_forces is not None:
            ext_forces = states.ext_forces
        else:
            ext_forces = jnp.zeros((_n_ext,), dtype=q.dtype)

        constants_array = constants.filter('model').to_array()
        return aba_fn(q, qd, tau, ext_forces, constants_array)

    return partial(aba_biosym, model=model)


def qddot_step_biosym(model, *, regularization=DEFAULT_ABA_REGULARIZATION, gravity_sign=-1.0):
    """Return a biosym-compatible joint-acceleration function."""
    aba_fn = get_aba_jax_model(model, regularization=regularization, gravity_sign=gravity_sign)
    _n_tau = model.tau.n
    _n_ext = model.ext_forces.n + model.ext_torques.n

    def qddot_biosym(states, constants):
        q = states.q
        qd = states.qd

        if "actuator_model" in model.run:
            tau = model.run["actuator_model"](states, constants).flatten()
        else:
            tau = jnp.zeros((_n_tau,), dtype=q.dtype)

        if "gc_model" in model.run:
            ext_forces, ext_moments = model.run["gc_model"](states, constants)
            ext_forces_concat = jnp.concatenate([ext_forces, ext_moments], axis=0).flatten()
        else:
            ext_forces_concat = jnp.zeros((_n_ext,), dtype=q.dtype)

        constants_array = constants.filter('model').to_array()
        return aba_fn(q, qd, tau, ext_forces_concat, constants_array)

    return qddot_biosym


def get_rnea_jax_model(model, *, gravity_sign=-1.0, ext_force_callback=None,
                       contact_callback=None, contact_body_slots=None, law_callback=None):
    """Return a pure-JAX Recursive Newton-Euler Algorithm (RNEA) kernel for the model.

    Returns a function rnea(q, qd, qdd, ext_input, constants) -> tau_rnea of shape (n_qd,).

    contact_callback : callable, optional
        `f(rotations, positions, velocities, constants) -> (forces, moments)`,
        called once after the kinematics sweep with this recursion's own
        per-body R(body<-ground), absolute position and spatial velocity, and
        returning ground-frame wrenches per contact slot (moments about each
        body's origin) -- i.e. `BaseContact.forward_from_kinematics`.

        This exists because the alternative is to compute contact-point
        kinematics *again*, symbolically: the contact model's lambdified SymPy
        expressions re-derive each point's full forward kinematics, which on a 3D
        model dominates everything else an OCP compiles and differentiates
        (EXPERIMENTS.md 3.4 -- 15-43x compile and 120-150x Jacobian, and flat
        rather than linear in contact-point count). The kinematics are already
        here; this hands them over.

        Note this is NOT `ext_force_callback` above, which is invoked outside
        this function with only (q, qd, constants, ext_input) and would
        therefore have to redo its own FK -- the very thing being avoided.
    contact_body_slots : array of int, optional
        Per body, its index into the contact model's per-body output, or -1 for
        bodies contact never touches. Required with contact_callback.
    law_callback : callable, optional
        `f(rotations, positions, velocities, constants, aux) -> rows`, called
        once after the kinematics sweep with this recursion's own per-body
        R(body<-ground), absolute position and spatial velocity, and the
        caller's `aux` array (the contact states). The returned rows are handed
        back next to the torques, so the rnea function returns `(tau, rows)`
        and takes `aux` as a sixth argument. This is how an implicit contact
        model builds its law rows from the kinematics already computed here,
        instead of running a second kinematics pass of its own.
    """
    if jax is None:
        raise ImportError("JAX is required for get_rnea_jax_model")

    if contact_callback is not None and contact_body_slots is None:
        raise ValueError("contact_callback requires contact_body_slots")

    runtime_model = _build_runtime_model(model)
    body_specs = runtime_model["body_specs"]
    g_indices = jnp.asarray(runtime_model["g_indices"], dtype=jnp.int32)
    n_qd = runtime_model["n_qd"]
    n_ext = runtime_model["n_ext"]

    def _run_rnea_impl(q, qd, qdd, ext_forces_conc, constants, aux=None):
        """
        Recursive Newton-Euler Algorithm (RNEA) — pure-JAX inverse dynamics.

        Returns tau_req = M(q,c) qdd + C(q,qd,c) + g(q,c) - J(q)^T f_ext.
        """
        float_dtype = q.dtype
        zero_vec3 = jnp.zeros((3,), dtype=float_dtype)
        zero_spatial = jnp.zeros((6, 1), dtype=float_dtype)
        identity3 = jnp.eye(3, dtype=float_dtype)

        q_pad   = jnp.concatenate([q,   jnp.zeros((1,), dtype=float_dtype)])
        qd_pad  = jnp.concatenate([qd,  jnp.zeros((1,), dtype=float_dtype)])
        qdd_pad = jnp.concatenate([qdd, jnp.zeros((1,), dtype=float_dtype)])
        ext_pad = jnp.concatenate([ext_forces_conc[:n_ext], jnp.zeros((1,), dtype=float_dtype)])

        # ── Pass 1: Forward kinematics ───────────────────────────────────────
        dpoly_list        = []  # p'(q_driver) per joint, the driven-joint Jacobian
        ddpoly_list       = []  # p''(q_driver), for the acceleration chain rule
        qd_driver_list    = []
        v_list            = []
        c_list            = []
        p_bias_list       = []  # v_i × (I_i v_i) − f_ext_i
        rotation_list     = []
        translation_list  = []
        subspace_list     = []
        abs_rotation_list = []
        # Absolute body positions are accumulated ONLY when contact asks for
        # them. This loop is unrolled at trace time, so the guard below keeps
        # the extra matmul out of the graph entirely on the ordinary path --
        # plain RNEA emits exactly the HLO it did before this hook existed, and
        # the OpenSim-comparison tests cannot drift because of it.
        abs_position_list = []
        Ibody_ww_list     = []
        Ibody_wv_list     = []
        Ibody_vw_list     = []
        Ibody_vv_list     = []

        for body_index, body_spec in enumerate(body_specs):
            dof = body_spec["dof"]
            # See the ABA sweep: driven joints map through their driver's coordinate.
            _poly   = jnp.asarray(body_spec["joint_polys"], dtype=float_dtype)
            _q_drv  = q_pad[jnp.asarray(body_spec["q_indices"],   dtype=jnp.int32)]
            _qd_drv = qd_pad[jnp.asarray(body_spec["qd_indices"], dtype=jnp.int32)]
            q_body, _dpoly, _ddpoly = _poly_and_derivatives(_poly, _q_drv)
            qd_body = _dpoly * _qd_drv
            # Pass 2 needs the Jacobian and its derivative again, for the
            # acceleration chain rule and for projecting tau back onto the driver.
            dpoly_list.append(_dpoly)
            ddpoly_list.append(_ddpoly)
            qd_driver_list.append(_qd_drv)
            mass       = constants[body_spec["mass_index"]]
            inertia_cm = _inertia_matrix_from_vector(constants[jnp.asarray(body_spec["inertia_indices"], dtype=jnp.int32)])
            com        = constants[jnp.asarray(body_spec["com_indices"],    dtype=jnp.int32)]
            translation_parent = constants[jnp.asarray(body_spec["offset_indices"], dtype=jnp.int32)]
            axes           = jnp.asarray(body_spec["joint_axes"],  dtype=float_dtype)
            joint_type_row = body_spec["joint_types"]

            # Start from the joint frame's fixed rotation rather than identity: each
            # hinge left-multiplies, giving R_child<-parent = R_jn ... R_j1 R_fixed,
            # i.e. the joint rotations act on axes already expressed in the joint
            # frame. Identity here silently mislocates every descendant of a rotated
            # joint frame.
            local_rotation  = jnp.asarray(body_spec["fixed_rotation"], dtype=float_dtype)
            hinge_rotations = []
            for joint_index in range(dof):
                joint_type = joint_type_row[joint_index]
                axis = axes[joint_index]
                if joint_type == SLIDE_JOINT:
                    # `translation_parent` is a parent-frame quantity (that is what
                    # _transform_motion assumes), but a slide axis is expressed in the
                    # joint frame -- rotate it back out before adding.
                    axis_in_parent = jnp.asarray(
                        body_spec["fixed_rotation"], dtype=float_dtype).T @ axis
                    translation_parent = translation_parent + axis_in_parent * q_body[joint_index]
                    hinge_rotations.append(identity3)
                elif joint_type == HINGE_JOINT:
                    passive_rotation = _passive_rotation(axis, q_body[joint_index], float_dtype)
                    local_rotation   = passive_rotation @ local_rotation
                    hinge_rotations.append(passive_rotation)
                else:
                    hinge_rotations.append(identity3)

            hinge_axes_in_body = [zero_vec3 for _ in range(dof)]
            suffix_rotation    = identity3
            for rev in range(dof - 1, -1, -1):
                if joint_type_row[rev] == HINGE_JOINT:
                    hinge_axes_in_body[rev] = suffix_rotation @ axes[rev]
                    suffix_rotation = suffix_rotation @ hinge_rotations[rev]

            subspace_columns = []
            v_joint    = zero_spatial
            c_joint    = zero_spatial
            v_previous = zero_spatial
            for joint_index in range(dof):
                joint_type = joint_type_row[joint_index]
                if joint_type == HINGE_JOINT:
                    column = jnp.vstack([hinge_axes_in_body[joint_index][:, None], jnp.zeros((3, 1), dtype=float_dtype)])
                elif joint_type == SLIDE_JOINT:
                    # The slide axis is a joint-frame quantity, but this column
                    # must be expressed in the body frame. `local_rotation` maps
                    # parent -> body (it already contains `fixed_rotation`), so
                    # rotate the axis out to the parent first; feeding it the
                    # joint-frame axis directly applies the fixed rotation twice.
                    # Invisible unless a joint has BOTH a rotated frame and a slide
                    # -- see the `custom_multiaxis` validation model.
                    axis_body = local_rotation @ (
                        jnp.asarray(body_spec["fixed_rotation"], dtype=float_dtype).T
                        @ axes[joint_index])
                    column    = jnp.vstack([jnp.zeros((3, 1), dtype=float_dtype), axis_body[:, None]])
                else:
                    column = jnp.zeros((6, 1), dtype=float_dtype)
                subspace_columns.append(column)

            # Accumulate the velocity-product bias along the *physical* chain, not
            # the order the axes happen to be declared in. biosym places a body's
            # origin with its slides and only then applies its hinges (see
            # build_reference_frames in model.py), so every slide sits closer to the
            # parent than every hinge regardless of listing order. OpenSim's
            # SpatialTransform declares rotations first, so list order is the
            # reverse of the physical one, and c_joint comes out wrong for any joint
            # carrying both -- a walker knee, or ground_pelvis with a rotated frame.
            chain_order = (
                [k for k in range(dof) if joint_type_row[k] == SLIDE_JOINT]
                + [k for k in range(dof) if joint_type_row[k] != SLIDE_JOINT]
            )
            for joint_index in chain_order:
                v_k = subspace_columns[joint_index] * qd_body[joint_index]
                c_joint = c_joint + _spatial_cross_motion(v_previous, v_k)
                v_joint = v_joint + v_k
                v_previous = v_previous + v_k

            subspace = jnp.concatenate(subspace_columns, axis=1) if dof > 0 else jnp.zeros((6, 0), dtype=float_dtype)

            parent_index = body_spec["parent"]
            if parent_index == -1:
                v_parent          = zero_spatial
                absolute_rotation = local_rotation
            else:
                v_parent          = v_list[parent_index]
                absolute_rotation = local_rotation @ abs_rotation_list[parent_index]

            if contact_callback is not None or law_callback is not None:
                abs_position_list.append(_absolute_position(
                    parent_index, translation_parent,
                    abs_position_list, abs_rotation_list))

            translation_col = translation_parent[:, None]
            v_body = _transform_motion(local_rotation, translation_col, v_parent) + v_joint
            c_body = c_joint + _spatial_cross_motion(v_body, v_joint)

            if body_spec["ext_force_indices"] is None:
                ext_force_ground = zero_vec3
            else:
                ext_force_ground = ext_pad[jnp.asarray(body_spec["ext_force_indices"], dtype=jnp.int32)]

            if body_spec["ext_torque_indices"] is None:
                ext_torque_ground = zero_vec3
            else:
                ext_torque_ground = ext_pad[jnp.asarray(body_spec["ext_torque_indices"], dtype=jnp.int32)]

            ext_force_body  = absolute_rotation @ ext_force_ground
            ext_torque_body = absolute_rotation @ ext_torque_ground
            ext_spatial = jnp.vstack([ext_torque_body[:, None], ext_force_body[:, None]])

            i_ww, i_wv, i_vw, i_vv = _body_inertia_blocks(mass, com, inertia_cm)
            momentum   = _apply_spatial_inertia(i_ww, i_wv, i_vw, i_vv, v_body)
            bias_force = _spatial_cross_force(v_body, momentum) - ext_spatial

            v_list.append(v_body)
            c_list.append(c_body)
            p_bias_list.append(bias_force)
            rotation_list.append(local_rotation)
            translation_list.append(translation_col)
            subspace_list.append(subspace)
            abs_rotation_list.append(absolute_rotation)
            Ibody_ww_list.append(i_ww)
            Ibody_wv_list.append(i_wv)
            Ibody_vw_list.append(i_vw)
            Ibody_vv_list.append(i_vv)

        # ── Contact, from the kinematics just computed ───────────────────────
        if contact_callback is not None:
            _subtract_contact_wrenches(
                p_bias_list, abs_rotation_list,
                *contact_callback(abs_rotation_list, abs_position_list, v_list, constants),
                contact_body_slots)

        # ── Law rows of an implicit contact model, from the same kinematics ──
        law_rows = (law_callback(abs_rotation_list, abs_position_list, v_list, constants, aux)
                    if law_callback is not None else None)

        # ── Pass 2: Forward accelerations with prescribed q̈ ──────────────────
        a_ground = jnp.vstack([jnp.zeros((3, 1), dtype=float_dtype), gravity_sign * constants[g_indices][:, None]])
        a_list = []
        for body_index, body_spec in enumerate(body_specs):
            parent_index = body_spec["parent"]
            parent_accel = a_ground if parent_index == -1 else a_list[parent_index]
            # Chain rule to second order: theta'' = p'(q) qdd + p''(q) qd^2.
            # Omitting this leaves gravity and Coriolis correct (they never touch
            # qdd) while silently corrupting the inertial term. The p'' term is
            # zero for an affine map, which is how it stayed hidden.
            _qdd_drv = qdd_pad[jnp.asarray(body_spec["qd_indices"], dtype=jnp.int32)]
            qdd_body = (dpoly_list[body_index] * _qdd_drv
                        + ddpoly_list[body_index] * qd_driver_list[body_index] ** 2)[:, None]
            a_body = (
                _transform_motion(rotation_list[body_index], translation_list[body_index], parent_accel)
                + c_list[body_index]
                + subspace_list[body_index] @ qdd_body
            )
            a_list.append(a_body)

        # ── Pass 3: Backward Newton-Euler force accumulation ─────────────────
        f_list = [
            _apply_spatial_inertia(Ibody_ww_list[i], Ibody_wv_list[i], Ibody_vw_list[i], Ibody_vv_list[i], a_list[i])
            + p_bias_list[i]
            for i in range(len(body_specs))
        ]

        tau_rnea = jnp.zeros((n_qd,), dtype=float_dtype)
        for body_index in range(len(body_specs) - 1, -1, -1):
            body_spec = body_specs[body_index]
            f_i = f_list[body_index]
            tau_i = subspace_list[body_index].T @ f_i      # shape (dof, 1)
            # Accumulate rather than assign: a driven joint's qd_index points at its
            # *driver's* coordinate, and its generalized force reaches that
            # coordinate through the same Jacobian its motion does --
            # dtheta_j/dq_driver = p'(q_driver). That is a function of the state,
            # not a constant, so it is read from pass 1 rather than baked in.
            # Free joints have p' = 1 and each own a unique index, and tau_rnea
            # starts at zero, so adding is equivalent to setting and order does
            # not matter.
            _jacobian = dpoly_list[body_index]
            for joint_index, qd_index in enumerate(body_spec["qd_indices"]):
                tau_rnea = tau_rnea.at[qd_index].add(
                    _jacobian[joint_index] * tau_i[joint_index, 0])
            parent_index = body_spec["parent"]
            if parent_index != -1:
                f_list[parent_index] = f_list[parent_index] + _transform_force_transpose(
                    rotation_list[body_index], translation_list[body_index], f_i
                )

        return tau_rnea if law_callback is None else (tau_rnea, law_rows)

    @jit
    def run_rnea(q, qd, qdd, ext_input, constants, aux=None):
        if ext_force_callback is not None:
            ext_forces_conc = ext_force_callback(q, qd, constants, ext_input)
        else:
            ext_forces_conc = ext_input
        return _run_rnea_impl(q, qd, qdd, ext_forces_conc, constants, aux)

    return run_rnea


def build_contact_hook(model):
    """Wire a model's ground-contact law into the recursion as a contact callback.

    Returns `(callback, body_slots)` for get_rnea_jax_model / get_aba_jax_model,
    or `(None, None)` when the model has no contact model to fuse.

    `body_slots` maps each body of the recursion onto its index in the contact
    model's per-body output, -1 where contact never touches it. Both orderings
    derive from `model.rigid_bodies`, so they line up by construction.
    """
    gc_model = getattr(model, "gc_model", None)
    if gc_model is None:
        return None, None

    # The recursion's own body ordering, which is NOT model.rigid_bodies' --
    # _build_runtime_model orders parents before children. Both the spec's body
    # indices and the slot map below must be built against this one.
    body_keys = [spec["name"] for spec in _build_runtime_model(model)["body_specs"]]

    spec = gc_model.kinematics_spec(model, body_keys)
    slots = np.full(len(body_keys), -1, dtype=int)
    for name in gc_model.get_bodies():
        if name in body_keys:
            slots[body_keys.index(name)] = gc_model._body_index(name)

    def callback(rotations, positions, velocities, constants):
        return gc_model.forward_from_kinematics(spec, rotations, positions, velocities)

    return callback, slots


def build_law_hook(model):
    """Wire an implicit contact model's law rows into the recursion as a law callback.

    Returns the callback for `get_rnea_jax_model(law_callback=...)`, or None when the model has no implicit contact
    model. The callback evaluates the contact law from the recursion's own kinematics and returns the rows
    ``contact state - law`` (`ImplicitContact.law_rows`), so the law needs no kinematics pass of its own.
    """
    gc_model = getattr(model, "gc_model", None)
    if gc_model is None or not getattr(gc_model, "implicit", False):
        return None
    body_keys = [spec["name"] for spec in _build_runtime_model(model)["body_specs"]]
    spec = gc_model.law_spec(model, body_keys)

    def callback(rotations, positions, velocities, constants, aux):
        return gc_model.law_rows(spec, rotations, positions, velocities, aux)

    return callback


def get_rnea_biosym(model, *, gravity_sign=-1.0, fuse_contact=False, law=False):
    """Return a biosym-compatible RNEA function.

    With `fuse_contact=True` the model's ground-contact forces are computed
    inside the recursion, from its own kinematics, and added to whatever
    `states.ext_forces` already carries -- so `states` need not (and normally
    does not) hold contact forces on that path. See get_rnea_jax_model's
    `contact_callback` for why this is worth doing.

    With `law=True` (an implicit contact model) the returned function gives `(tau, law_rows)`: the torques and the
    rows ``contact state - law`` of the contact model, both from the one kinematics sweep (see `build_law_hook`).
    """
    contact_callback, contact_body_slots = (
        build_contact_hook(model) if fuse_contact else (None, None))
    law_callback = build_law_hook(model) if law else None
    if law and law_callback is None:
        raise ValueError("get_rnea_biosym(law=True) needs a model with an implicit contact model.")
    rnea_fn = get_rnea_jax_model(
        model, gravity_sign=gravity_sign,
        contact_callback=contact_callback, contact_body_slots=contact_body_slots, law_callback=law_callback)
    _n_accs = model.accs.n
    _n_ext = model.ext_forces.n + model.ext_torques.n

    def rnea_biosym(states, constants, model):
        q = states.q
        qd = states.qd

        if getattr(states, "qdd", None) is not None:
            qdd = states.qdd
        else:
            qdd = jnp.zeros((_n_accs,), dtype=q.dtype)

        # Concatenate forces and torques
        if states.ext_forces is not None and states.ext_torques is not None:
            ext_forces = jnp.concatenate([states.ext_forces, states.ext_torques], axis=-1)
        elif states.ext_forces is not None:
            ext_forces = states.ext_forces
        else:
            ext_forces = jnp.zeros((_n_ext,), dtype=q.dtype)

        constants_array = constants.filter('model').to_array()
        if law_callback is not None:
            return rnea_fn(q, qd, qdd, ext_forces, constants_array, jnp.asarray(states.gc_model))
        return rnea_fn(q, qd, qdd, ext_forces, constants_array)

    return partial(rnea_biosym, model=model)
