import torch
import torch.nn.functional as F

"""
    Usage:
        NN predicts 16-dimensional gc_model tensor with shape (..., 16) ordered as:
        [r_ankle_x, r_ankle_y, r_ankle_xdot, r_ankle_ydot, r_ankle_phi,
         r_ankle_phidot, l_ankle_x, l_ankle_y, l_ankle_xdot, l_ankle_ydot,
         l_ankle_phi, l_ankle_phidot, _, _, mu_right, mu_left]
        grf, moments, blended_contact_states, loss_sliding = sliding_contact_point_from_gc_model(gc_model, learned_mu=True)
        --> put grf and moments into the model's state vector (before running any other dynamics or loss computations that depend on them)
        --> add loss_sliding to the overall loss for training
        --> blended_contact_states can be used for visualization or additional losses if desired
"""


def sliding_contact_point_from_gc_model(gc_model, device=None, learned_mu=True):
    """
    Compute blended heel/toe ground-contact forces from ankle kinematics.

    Parameters
    ----------
    gc_model : torch.Tensor
        Tensor with shape (..., 16) ordered as:
        [r_ankle_x, r_ankle_y, r_ankle_xdot, r_ankle_ydot, r_ankle_phi,
         r_ankle_phidot, l_ankle_x, l_ankle_y, l_ankle_xdot, l_ankle_ydot,
         l_ankle_phi, l_ankle_phidot, _, _, mu_right, mu_left]
    device : torch.device | str | None
        Device for the returned tensors. Defaults to gc_model.device.
    learned_mu : torch.Tensor | bool | None
        Optional multiplicative friction scaling with shape (..., 2).

    Returns
    -------
    grf : torch.Tensor
        Ground reaction forces with shape (..., 6) ordered as
        [right_fx, right_fy, right_fz, left_fx, left_fy, left_fz].
    moments : torch.Tensor
        Moments with shape (..., 6) ordered as
        [right_mx, right_my, right_mz, left_mx, left_my, left_mz].
    blended_contact_states : dict[str, torch.Tensor]
        Per-foot blended contact states with shape (..., 4) ordered as
        [x, y, xdot, ydot].
    loss_sliding : torch.Tensor
        Mean sliding penalty over heel and toe contact-point slip speeds.
    """
    if gc_model.shape[-1] != 16:
        raise ValueError(f"Expected gc_model.shape[-1] == 16, got {gc_model.shape[-1]}")

    device = gc_model.device if device is None else torch.device(device)
    dtype = gc_model.dtype

    heel_offset_x = torch.tensor(-0.06, dtype=dtype, device=gc_model.device)
    toe_offset_x = torch.tensor(0.1636, dtype=dtype, device=gc_model.device)
    contact_offset_y = torch.tensor(-0.0702, dtype=dtype, device=gc_model.device)

    contact_stiffness_bw_per_meter = torch.tensor(100.0, dtype=dtype, device=gc_model.device)
    contact_damping = torch.tensor(0.75, dtype=dtype, device=gc_model.device)
    body_weight_newtons = torch.tensor(9.81, dtype=dtype, device=gc_model.device)
    stiffness_newtons_per_meter = contact_stiffness_bw_per_meter * body_weight_newtons

    vertical_softplus_beta = 3e2

    right_ankle_x = gc_model[..., 0]
    right_ankle_y = gc_model[..., 1]
    right_ankle_xdot = gc_model[..., 2]
    right_ankle_ydot = gc_model[..., 3]
    right_ankle_phi = gc_model[..., 4]
    right_ankle_phidot = gc_model[..., 5]

    left_ankle_x = gc_model[..., 6]
    left_ankle_y = gc_model[..., 7]
    left_ankle_xdot = gc_model[..., 8]
    left_ankle_ydot = gc_model[..., 9]
    left_ankle_phi = gc_model[..., 10]
    left_ankle_phidot = gc_model[..., 11]

    mu_right = torch.tanh(gc_model[..., 14])
    mu_left = torch.tanh(gc_model[..., 15])
    if torch.is_tensor(learned_mu):
        mu_right = mu_right * learned_mu[..., 0]
        mu_left = mu_left * learned_mu[..., 1]

    def make_contact_state(ankle_x, ankle_y, ankle_xdot, ankle_ydot, ankle_phi, ankle_phidot, local_x):
        cos_phi = torch.cos(ankle_phi)
        sin_phi = torch.sin(ankle_phi)

        contact_x = ankle_x + cos_phi * local_x - sin_phi * contact_offset_y
        contact_y = ankle_y + sin_phi * local_x + cos_phi * contact_offset_y

        contact_xdot = ankle_xdot + ankle_phidot * (-sin_phi * local_x - cos_phi * contact_offset_y)
        contact_ydot = ankle_ydot + ankle_phidot * (cos_phi * local_x - sin_phi * contact_offset_y)

        return torch.stack([contact_x, contact_y, contact_xdot, contact_ydot], dim=-1)

    right_heel_state = make_contact_state(
        right_ankle_x,
        right_ankle_y,
        right_ankle_xdot,
        right_ankle_ydot,
        right_ankle_phi,
        right_ankle_phidot,
        heel_offset_x,
    )
    right_toe_state = make_contact_state(
        right_ankle_x,
        right_ankle_y,
        right_ankle_xdot,
        right_ankle_ydot,
        right_ankle_phi,
        right_ankle_phidot,
        toe_offset_x,
    )
    left_heel_state = make_contact_state(
        left_ankle_x,
        left_ankle_y,
        left_ankle_xdot,
        left_ankle_ydot,
        left_ankle_phi,
        left_ankle_phidot,
        heel_offset_x,
    )
    left_toe_state = make_contact_state(
        left_ankle_x,
        left_ankle_y,
        left_ankle_xdot,
        left_ankle_ydot,
        left_ankle_phi,
        left_ankle_phidot,
        toe_offset_x,
    )

    right_contact_weight = torch.tanh(right_ankle_phi.unsqueeze(-1) * 7.0) / 2.0 + 0.5
    left_contact_weight = torch.tanh(left_ankle_phi.unsqueeze(-1) * 7.0) / 2.0 + 0.5

    blended_right_contact = right_contact_weight * right_heel_state + (1.0 - right_contact_weight) * right_toe_state
    blended_left_contact = left_contact_weight * left_heel_state + (1.0 - left_contact_weight) * left_toe_state

    def make_planar_contact_force(contact_state, friction_coefficient):
        contact_y = contact_state[..., 1]
        contact_ydot = contact_state[..., 3]

        normal_force = stiffness_newtons_per_meter * F.softplus(-contact_y, beta=vertical_softplus_beta)
        normal_force = normal_force * (1.0 - contact_damping * contact_ydot) - contact_y * 1e-1

        tangential_force = normal_force * friction_coefficient

        normal_force = normal_force - torch.relu(contact_y) * 1e-1
        return tangential_force, normal_force

    right_fx, right_fy = make_planar_contact_force(blended_right_contact, mu_right)
    left_fx, left_fy = make_planar_contact_force(blended_left_contact, mu_left)

    right_force = torch.stack([right_fx, right_fy, torch.zeros_like(right_fx)], dim=-1)
    left_force = torch.stack([left_fx, left_fy, torch.zeros_like(left_fx)], dim=-1)
    grf = torch.cat([right_force, left_force], dim=-1).to(device)

    blended_contact_states = {
        "ankle_r": blended_right_contact.to(device),
        "ankle_l": blended_left_contact.to(device),
    }

    right_mz = (
        (blended_right_contact[..., 0] - right_ankle_x) * right_fy
        - (blended_right_contact[..., 1] - right_ankle_y) * right_fx
    )
    left_mz = (
        (blended_left_contact[..., 0] - left_ankle_x) * left_fy
        - (blended_left_contact[..., 1] - left_ankle_y) * left_fx
    )
    right_moment = torch.stack(
        [torch.zeros_like(right_mz), torch.zeros_like(right_mz), right_mz],
        dim=-1,
    )
    left_moment = torch.stack(
        [torch.zeros_like(left_mz), torch.zeros_like(left_mz), left_mz],
        dim=-1,
    )
    moments = torch.cat([right_moment, left_moment], dim=-1).to(device)

    vertical_contact_load = torch.stack([right_fy, right_fy, left_fy, left_fy], dim=-1)
    contact_slip_speed = torch.cat(
        [
            right_heel_state[..., 2:3],
            right_toe_state[..., 2:3],
            left_heel_state[..., 2:3],
            left_toe_state[..., 2:3],
        ],
        dim=-1,
    )
    sliding_penalty = torch.abs(torch.relu(vertical_contact_load) * torch.relu(torch.abs(contact_slip_speed)))
    loss_sliding = (sliding_penalty**2.0).mean().to(device)

    # Reorder to left foot first (from gait2dc model!)
    return grf[..., [3,4,5,0,1,2]], moments[..., [3,4,5,0,1,2]], blended_contact_states, loss_sliding