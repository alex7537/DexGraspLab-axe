"""Six grasp rewards with raw force in N and bounded reward contributions."""

import math
import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_error_magnitude, subtract_frame_transforms

from ..common.observations import filtered_force_vectors_w
from .observations import object_twist_in_wrist_frame

_POSE_DEADBAND = (0.003, math.radians(5))
_POSE_SCALE = (0.02, math.radians(30))


def pose_quality(distance, angle):
    return torch.exp(
        -((distance - _POSE_DEADBAND[0]).clamp_min(0) / _POSE_SCALE[0]).square()
        - ((angle - _POSE_DEADBAND[1]).clamp_min(0) / _POSE_SCALE[1]).square()
    )


class GraspState(ManagerTermBase):
    """The first reward computes shared frame data for the other five terms."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.close_pose = torch.zeros((self.num_envs, 7), device=self.device)
        self.close_pose[:, 6] = 1
        self.grasp_pose = self.close_pose.clone()
        self.grasp_q = torch.zeros((self.num_envs, 6), device=self.device)
        self.close_ready = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.grasp_ready = self.close_ready.clone()
        self.contact_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.previous_target = env.action_manager.get_term("hand").processed_actions.clone()
        env._a2d_grasp_reward = self

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.close_ready[ids] = False
        self.grasp_ready[ids] = False
        self.contact_steps[ids] = 0
        self.previous_target[ids] = self._env.action_manager.get_term("hand").processed_actions[ids]

    def __call__(self, env, object_cfg, wrist_cfg, sensor_names, target_height_m,
                 linear_speed_scale, angular_speed_scale, contact_threshold_n,
                 opening_tolerance_fraction, stability_floor=1.0,
                 stability_gain=0.5, coverage_exponent=1.0,
                 pose_stability_floor=1.0):
        obj, robot = env.scene[object_cfg.name], env.scene[wrist_cfg.name]
        hand = env.action_manager.get_term("hand")
        steps = env.episode_length_buf
        closing = (steps >= max(hand.cfg.preclose_hold_steps, hand.cfg.approach_duration_steps)) & (steps < hand.cfg.lift_start_step)
        carrying = steps >= hand.cfg.lift_start_step
        pose = torch.cat((obj.data.root_pos_w, obj.data.root_quat_w), -1)
        wrist = wrist_cfg.body_ids[0]
        relative = torch.cat(subtract_frame_transforms(
            robot.data.body_pos_w[:, wrist], robot.data.body_quat_w[:, wrist],
            pose[:, :3], pose[:, 3:]), -1)
        q = robot.data.joint_pos[:, hand._active_joint_ids]
        mask = env._a2d_required_finger_mask > 0.5
        self.force = filtered_force_vectors_w(env, sensor_names).norm(dim=-1)
        touches = self.force >= contact_threshold_n
        count = (touches & mask).sum(-1)
        required = mask.sum(-1) * env._a2d_minimum_contact_fraction
        allowed = ~(touches & ~mask).any(-1) & env._a2d_success_inactive_valid
        coverage = (count / required).clamp_max(1) * allowed
        contact = (count >= required) & allowed
        self.height = pose[:, 2] - env._a2d_object_spawn_pos_w[:, 2]
        capture = (closing | carrying) & ~self.close_ready
        self.close_pose[capture] = pose[capture]
        self.close_ready |= capture
        close_distance = (pose[:, :2] - self.close_pose[:, :2]).norm(dim=-1)
        close_angle = quat_error_magnitude(pose[:, 3:], self.close_pose[:, 3:])
        self.contact_steps[:] = torch.where(contact & (closing | carrying), self.contact_steps + 1, 0)
        capture = (self.contact_steps >= 3) & (
            (closing & (close_distance <= 0.01) & (close_angle <= torch.pi / 12))
            | (carrying & ~self.grasp_ready & (self.height > 0.002)))
        self.grasp_pose[capture], self.grasp_q[capture] = relative[capture], q[capture]
        self.grasp_ready |= capture
        distance = (relative[:, :3] - self.grasp_pose[:, :3]).norm(dim=-1)
        angle = quat_error_magnitude(relative[:, 3:], self.grasp_pose[:, 3:])
        grasp_pose_quality = pose_quality(distance, angle)
        self.object_cost = torch.where(closing, 1 - pose_quality(close_distance, close_angle),
            carrying * self.grasp_ready * (1 - grasp_pose_quality))
        span = env._a2d_hand_closed_qpos6 - env._a2d_hand_open_qpos6
        joint_mask = torch.cat((mask, mask[:, :1]), -1)
        directional = joint_mask & (span.abs() > 1e-4)
        directional[:, 0] = False  # Opposition has no unambiguous tightening direction.
        opening = ((self.grasp_q - q) * span.sign() - opening_tolerance_fraction * span.abs()).clamp_min(0)
        error = (opening / (0.25 * span.abs()).clamp_min(1e-4)).square() * directional
        self.hand_cost = (1 - torch.exp(-error.sum(-1) / joint_mask.sum(-1))) * carrying * self.grasp_ready
        velocity = (hand.processed_actions - self.previous_target) / env.step_dt
        self.action_cost = (velocity.square() * joint_mask).sum(-1) / joint_mask.sum(-1)
        self.previous_target[:] = hand.processed_actions
        twist = object_twist_in_wrist_frame(env, object_cfg, wrist_cfg)
        stable = torch.exp(-twist[:, :3].norm(dim=-1) / linear_speed_scale
                           - twist[:, 3:].norm(dim=-1) / angular_speed_scale)
        self.contact_reward = closing * coverage
        stability_score = stability_floor + stability_gain * stable
        pose_score = torch.where(
            self.grasp_ready,
            pose_stability_floor + (1.0 - pose_stability_floor) * grasp_pose_quality,
            torch.ones_like(grasp_pose_quality),
        )
        carry_coverage = coverage.pow(coverage_exponent)
        return carrying * (self.height / target_height_m).clamp(0, 1) * carry_coverage * stability_score * pose_score


def pose_retention(env):
    state = env._a2d_grasp_reward
    return state.object_cost + state.hand_cost


def action_smoothness(env):
    return env._a2d_grasp_reward.action_cost


class OutcomeEvents(ManagerTermBase):
    """One charge per event; force peaks need consecutive confirmation."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.armed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.paid = torch.zeros((self.num_envs, 3), dtype=torch.bool, device=self.device)
        self.lost_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.force_steps = self.lost_steps.clone()
        self.last_overforce = self.armed.clone()
        self.peak_height = torch.zeros(self.num_envs, device=self.device)
        self.retention_loss_m = self.peak_height.clone()
        env._a2d_outcome_events = self

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.armed[ids] = False
        self.paid[ids] = False
        self.lost_steps[ids] = 0
        self.force_steps[ids] = 0
        self.peak_height[ids] = 0.0
        self.retention_loss_m[ids] = 0.0
        # Keep terminal-frame diagnostics available after an automatic reset.

    def __call__(self, env, arm_height_m=0.04, loss_height_m=0.02,
                 confirmation_frames=3, maximum_force_n=100.0, event_points=5.0,
                 retention_deadband_m=0.0, retention_range_m=1.0,
                 retention_max_points_per_s=0.0):
        state = env._a2d_grasp_reward
        self.peak_height[:] = torch.maximum(self.peak_height, state.height)
        self.armed |= state.height >= arm_height_m
        self.retention_loss_m[:] = (self.peak_height - state.height).clamp_min(0.0)
        retention_cost = float(retention_max_points_per_s) * (
            (self.retention_loss_m - float(retention_deadband_m)).clamp_min(0.0)
            / float(retention_range_m)
        ).clamp_max(1.0) * self.armed
        lost = self.armed & (state.height < loss_height_m)
        self.lost_steps[:] = torch.where(lost, self.lost_steps + 1, 0)
        self.force_steps[:] = torch.where(state.force.max(-1).values > maximum_force_n, self.force_steps + 1, 0)
        self.last_overforce[:] = self.force_steps >= confirmation_frames
        dropped = env.termination_manager.get_term("dropped")
        finished = env.termination_manager.get_term("time_out") | env.termination_manager.get_term("success")
        self.last_success = finished & (state.height >= arm_height_m) & ~dropped
        self.last_drop = dropped | (self.lost_steps >= confirmation_frames)
        events = torch.stack((self.last_success, self.last_drop, self.last_overforce), -1)
        fresh = events & ~self.paid
        self.paid |= events
        event_reward = event_points * (fresh[:, 0].float() - fresh[:, 1:].float().sum(-1)) / env.step_dt
        return event_reward - retention_cost
