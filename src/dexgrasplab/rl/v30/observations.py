"""Mass, phase, and closure observations for the retained policy."""

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

from ..common import observations as shared_observations


def normalized_object_mass(env) -> torch.Tensor:
    """Mass tier as log2(mass / 0.1 kg): -1, 0, or +1."""
    values = getattr(env, "_a2d_normalized_mass", None)
    if values is None:
        # ObservationManager probes term shapes before reset events initialize
        # the fixed per-environment mass tiers.
        return torch.zeros((env.num_envs, 1), dtype=torch.float32, device=env.device)
    return values.unsqueeze(-1)


def scripted_arm_phase(env) -> torch.Tensor:
    """Approach/close/lift/hold one-hot plus normalized lift progress."""
    return shared_observations.scripted_arm_state(env, action_name="hand")


def normalized_closure_progress(env) -> torch.Tensor:
    """Actual active-joint position in each seed's open-to-closed interval."""
    action = env.action_manager.get_term("hand")
    actual = env.scene["robot"].data.joint_pos[:, action._active_joint_ids]
    span = env._a2d_hand_closed_qpos6 - env._a2d_hand_open_qpos6
    return torch.where(
        span.abs() > 1.0e-4,
        (actual - env._a2d_hand_open_qpos6) / span,
        torch.zeros_like(actual),
    ).clamp(-0.5, 1.5)


def normalized_closure_span(env) -> torch.Tensor:
    """Seed-specific action range, scaled by the observed 1.5 rad range."""
    span = env._a2d_hand_closed_qpos6 - env._a2d_hand_open_qpos6
    return (span / 1.5).clamp(-1.0, 1.0)


def close_phase_progress(env) -> torch.Tensor:
    """Normalized time within the scripted approach-to-lift close window."""
    action = env.action_manager.get_term("hand")
    start = float(action.cfg.approach_duration_steps)
    duration = float(action.cfg.lift_start_step - action.cfg.approach_duration_steps)
    steps = getattr(env, "episode_length_buf", None)
    if steps is None:
        return torch.zeros((env.num_envs, 1), device=env.device)
    return ((steps.float() - start) / duration).clamp(0.0, 1.0).unsqueeze(-1)


def target_closure_progress(env) -> torch.Tensor:
    """Rate-limited target in each reset pose's open-to-closed interval."""
    hand = env.action_manager.get_term("hand")
    open_q = env._a2d_hand_open_qpos6
    span = env._a2d_hand_closed_qpos6 - open_q
    return torch.where(
        span.abs() > 1.0e-4,
        (hand.processed_actions - open_q) / span,
        torch.zeros_like(span),
    ).clamp(-0.5, 1.5)


def active_hand_joint_pos(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return robot.data.joint_pos[:, asset_cfg.joint_ids]


def active_hand_joint_vel(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return robot.data.joint_vel[:, asset_cfg.joint_ids]


def required_finger_mask(env) -> torch.Tensor:
    return env._a2d_required_finger_mask


def object_twist_in_wrist_frame(
    env, object_cfg: SceneEntityCfg, wrist_cfg: SceneEntityCfg
) -> torch.Tensor:
    robot: Articulation = env.scene[wrist_cfg.name]
    target: RigidObject = env.scene[object_cfg.name]
    wrist_id = wrist_cfg.body_ids[0]
    wrist_pos_w = robot.data.body_pos_w[:, wrist_id, :]
    wrist_quat_w = robot.data.body_quat_w[:, wrist_id, :]
    wrist_lin_vel_w = robot.data.body_lin_vel_w[:, wrist_id, :]
    wrist_ang_vel_w = robot.data.body_ang_vel_w[:, wrist_id, :]
    object_offset_w = target.data.root_pos_w - wrist_pos_w
    wrist_velocity_at_object_w = wrist_lin_vel_w + torch.linalg.cross(
        wrist_ang_vel_w, object_offset_w
    )
    relative_lin_vel_w = target.data.root_lin_vel_w - wrist_velocity_at_object_w
    relative_ang_vel_w = target.data.root_ang_vel_w - wrist_ang_vel_w
    return torch.cat(
        (
            quat_apply_inverse(wrist_quat_w, relative_lin_vel_w),
            quat_apply_inverse(wrist_quat_w, relative_ang_vel_w),
        ),
        dim=-1,
    )
