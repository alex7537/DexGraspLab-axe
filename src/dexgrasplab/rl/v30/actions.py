"""V30 mask-conditioned hand actions with scripted arm approach and lift."""

from collections.abc import Sequence
import torch
import torch.nn.functional as torch_f
from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from ..common.constants import ARM2_JOINT_NAMES, RIGHT_HAND_ACTIVE_JOINTS, RIGHT_HAND_ALL_JOINTS
from ..common.hand_actions import expand_active_hand_targets
from ..common.pool import load_reset_pool
from .goals import POWER_GRASP, masks, minimum_contact_fractions


class A2DGraspHandAction(ActionTerm):
    """Map six normalized targets to the physical hand while scripting arm lift."""

    cfg: "A2DGraspHandActionCfg"
    _asset: Articulation

    def __init__(self, cfg: "A2DGraspHandActionCfg", env):
        super().__init__(cfg, env)
        self._active_joint_ids, _ = self._asset.find_joints(
            list(RIGHT_HAND_ACTIVE_JOINTS), preserve_order=True
        )
        self._all_hand_joint_ids, _ = self._asset.find_joints(
            list(RIGHT_HAND_ALL_JOINTS), preserve_order=True
        )
        self._arm2_joint_ids, _ = self._asset.find_joints(
            list(ARM2_JOINT_NAMES), preserve_order=True
        )
        if len(self._active_joint_ids) != 6 or len(self._all_hand_joint_ids) != 11:
            raise RuntimeError(
                "A2D power-grasp action expected 6 active and 11 physical right-hand joints, "
                f"got {len(self._active_joint_ids)} and {len(self._all_hand_joint_ids)}"
            )

        pool = load_reset_pool(cfg.reset_pool_path)
        first = 0
        device = self.device
        self._raw_actions = torch.zeros((self.num_envs, 6), device=device)
        self._processed_actions = pool.hand_open_qpos6[first].to(device).repeat(self.num_envs, 1)

        env._a2d_hand_open_qpos6 = self._processed_actions.clone()
        env._a2d_hand_closed_qpos6 = pool.hand_closed_qpos6[first].to(device).repeat(self.num_envs, 1)
        env._a2d_grasp_type = torch.full(
            (self.num_envs,), POWER_GRASP, dtype=torch.long, device=device
        )
        env._a2d_goal_required_finger_masks = masks(device)
        env._a2d_goal_minimum_contact_fractions = minimum_contact_fractions(device)
        env._a2d_required_finger_mask = env._a2d_goal_required_finger_masks[
            env._a2d_grasp_type
        ]
        env._a2d_minimum_contact_fraction = env._a2d_goal_minimum_contact_fractions[
            env._a2d_grasp_type
        ]
        env._a2d_arm2_pregrasp_qpos = pool.arm2_pregrasp_qpos[first].to(device).repeat(self.num_envs, 1)
        env._a2d_arm2_grasp_qpos = pool.arm2_grasp_qpos[first].to(device).repeat(self.num_envs, 1)
        env._a2d_arm2_lift_qpos = pool.arm2_lift_qpos[first].to(device).repeat(self.num_envs, 1)
        env._a2d_object_spawn_pos_w = (
            pool.object_pose_env[first, :3].to(device).repeat(self.num_envs, 1)
            + env.scene.env_origins
        )
        env._a2d_reset_sample_index = torch.zeros(self.num_envs, dtype=torch.long, device=device)

        soft_limits = self._asset.data.soft_joint_pos_limits[0, self._active_joint_ids]
        self._active_lower_limits = soft_limits[:, 0]
        self._active_upper_limits = soft_limits[:, 1]
        self._current_arm_target = env._a2d_arm2_grasp_qpos.clone()

        print(
            "[A2D-PowerGrasp] reset pool: "
            f"path={pool.source_path} entries={pool.count} "
            f"approach_distance_m=[{pool.approach_distance_m.min().item():.4f}, "
            f"{pool.approach_distance_m.max().item():.4f}]"
        )

    @property
    def action_dim(self) -> int:
        return 6

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def lift_progress(self) -> torch.Tensor:
        steps = self._episode_steps().to(dtype=torch.float32)
        return ((steps - float(self.cfg.lift_start_step)) / float(self.cfg.lift_duration_steps)).clamp(0.0, 1.0)

    @property
    def phase_one_hot(self) -> torch.Tensor:
        steps = self._episode_steps()
        lift_end = self.cfg.lift_start_step + self.cfg.lift_duration_steps
        phase = torch.where(
            steps < int(self.cfg.approach_duration_steps), torch.zeros_like(steps),
            torch.where(steps < self.cfg.lift_start_step, torch.ones_like(steps),
                        torch.where(steps < lift_end, torch.full_like(steps, 2), torch.full_like(steps, 3))),
        )
        return torch_f.one_hot(phase, num_classes=4).to(dtype=torch.float32)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        indices = slice(None) if env_ids is None else env_ids
        self._raw_actions[indices] = 0.0
        self._processed_actions[indices] = self._env._a2d_hand_open_qpos6[indices]
        if int(self.cfg.approach_duration_steps) > 0:
            self._current_arm_target[indices] = self._env._a2d_arm2_pregrasp_qpos[indices]
        else:
            self._current_arm_target[indices] = self._env._a2d_arm2_grasp_qpos[indices]

    def process_actions(self, actions: torch.Tensor) -> None:
        mask = self._env._a2d_required_finger_mask
        joint_mask = torch.cat((mask, mask[:, :1]), dim=-1)
        actions = torch.where(joint_mask > 0.5, actions, -torch.ones_like(actions))
        self._raw_actions[:] = actions
        normalized = 0.5 * (actions.clamp(-1.0, 1.0) + 1.0)
        open_target = self._env._a2d_hand_open_qpos6
        closed_target = self._env._a2d_hand_closed_qpos6
        desired = open_target + normalized * (closed_target - open_target)
        hold_open = self._episode_steps() < int(self.cfg.preclose_hold_steps)
        desired = torch.where(hold_open.unsqueeze(-1), open_target, desired)
        desired = torch.maximum(desired, self._active_lower_limits)
        desired = torch.minimum(desired, self._active_upper_limits)
        delta = (desired - self._processed_actions).clamp(
            -float(self.cfg.max_hand_target_delta_rad),
            float(self.cfg.max_hand_target_delta_rad),
        )
        self._processed_actions[:] = self._processed_actions + delta

    def apply_actions(self) -> None:
        hand_targets = expand_active_hand_targets(self._processed_actions)
        self._asset.set_joint_position_target(
            hand_targets,
            joint_ids=self._all_hand_joint_ids,
        )

        # Advance the arm target on every physics step; lift_progress remains
        # on the control-step clock used by observations and rewards.
        decimation = int(self._env.cfg.decimation)
        substep = (self._env._sim_step_counter - 1) % decimation
        lift_time = self._episode_steps().to(dtype=torch.float32) + substep / decimation
        lift_u = (
            (lift_time - float(self.cfg.lift_start_step)) / float(self.cfg.lift_duration_steps)
        ).clamp(0.0, 1.0)
        lift_alpha = (lift_u**3 * (10.0 - 15.0 * lift_u + 6.0 * lift_u**2)).unsqueeze(-1)
        lift_target = (
            (1.0 - lift_alpha) * self._env._a2d_arm2_grasp_qpos
            + lift_alpha * self._env._a2d_arm2_lift_qpos
        )
        approach_steps = int(self.cfg.approach_duration_steps)
        if approach_steps > 0:
            steps = self._episode_steps()
            approach_alpha = (
                steps.to(dtype=torch.float32) / float(approach_steps)
            ).clamp(0.0, 1.0).unsqueeze(-1)
            approach_target = (
                (1.0 - approach_alpha) * self._env._a2d_arm2_pregrasp_qpos
                + approach_alpha * self._env._a2d_arm2_grasp_qpos
            )
            self._current_arm_target[:] = torch.where(
                (steps < approach_steps).unsqueeze(-1),
                approach_target,
                lift_target,
            )
        else:
            self._current_arm_target[:] = lift_target
        self._asset.set_joint_position_target(
            self._current_arm_target,
            joint_ids=self._arm2_joint_ids,
        )

    def _episode_steps(self) -> torch.Tensor:
        return self._env.episode_length_buf


@configclass
class A2DGraspHandActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = A2DGraspHandAction
    asset_name: str = "robot"
    reset_pool_path: str = ""
    max_hand_target_delta_rad: float = 0.08
    approach_duration_steps: int = 0
    preclose_hold_steps: int = 1
    lift_start_step: int = 45
    lift_duration_steps: int = 30
