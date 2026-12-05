"""Termination conditions for mask-conditioned functional grasps."""

from collections.abc import Sequence

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

from ..common.observations import filtered_force_vectors_w
from .observations import active_hand_joint_pos


def object_dropped(env, object_cfg: SceneEntityCfg, drop_distance_m: float) -> torch.Tensor:
    target: RigidObject = env.scene[object_cfg.name]
    return target.data.root_pos_w[:, 2] < (
        env._a2d_object_spawn_pos_w[:, 2] - float(drop_distance_m)
    )


def grasp_succeeded(
    env,
    object_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    sensor_names: Sequence[str],
    target_height_m: float,
    contact_threshold_n: float,
    inactive_closure_tolerance: float,
    success_after_step: int,
    valid_hold_steps: int,
) -> torch.Tensor:
    target: RigidObject = env.scene[object_cfg.name]
    lifted = (
        target.data.root_pos_w[:, 2] - env._a2d_object_spawn_pos_w[:, 2]
        >= float(target_height_m)
    )

    force = torch.linalg.norm(filtered_force_vectors_w(env, sensor_names), dim=-1)
    contact = force >= float(contact_threshold_n)
    mask = env._a2d_required_finger_mask > 0.5
    required_contacts = (contact & mask).sum(dim=-1)
    required_count = mask.sum(dim=-1)
    required_valid = torch.where(
        env._a2d_grasp_type == 2,
        required_contacts >= 4,
        required_contacts == required_count,
    )
    non_target_contact = torch.any(contact & ~mask, dim=-1)
    contact_valid = required_valid & (
        (env._a2d_grasp_type == 2) | ~non_target_contact
    )

    qpos = active_hand_joint_pos(env, asset_cfg)
    open_qpos = env._a2d_hand_open_qpos6
    joint_range = (env._a2d_hand_closed_qpos6 - open_qpos).abs().clamp_min(0.1)
    normalized_closure = ((qpos - open_qpos) / joint_range).abs()
    joint_mask = torch.cat((mask, mask[:, :1]), dim=-1)
    inactive_closed = torch.where(
        ~joint_mask, normalized_closure, torch.zeros_like(normalized_closure)
    ).max(dim=-1).values
    inactive_valid = (env._a2d_grasp_type == 2) | (
        inactive_closed <= float(inactive_closure_tolerance)
    )

    step_ready = env.episode_length_buf >= int(success_after_step)
    valid = (
        lifted
        & contact_valid
        & inactive_valid
        & step_ready
    )
    if not hasattr(env, "_a2d_success_hold_steps"):
        env._a2d_success_hold_steps = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
    env._a2d_success_hold_steps[:] = torch.where(
        valid,
        env._a2d_success_hold_steps + 1,
        torch.zeros_like(env._a2d_success_hold_steps),
    )
    hold_ready = env._a2d_success_hold_steps >= int(valid_hold_steps)
    env._a2d_success_lifted = lifted
    env._a2d_success_finger_contact = contact
    env._a2d_success_valid_contact = contact_valid
    env._a2d_success_inactive_valid = inactive_valid
    env._a2d_success_step_ready = step_ready
    env._a2d_success_hold_ready = hold_ready
    return hold_ready
