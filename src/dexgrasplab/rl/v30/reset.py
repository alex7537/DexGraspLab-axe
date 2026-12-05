"""Reset V30 from compatible grasp seeds, paired across object/mass replicas."""

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul

from ..common.constants import ARM2_JOINT_NAMES, RIGHT_HAND_ALL_JOINTS
from ..common.hand_actions import expand_active_hand_targets
from ..common.pool import load_reset_pool
from .data import MASS_LEVELS_KG, OBJECT_ORDER


@dataclass
class _PairedAssignment:
    grasp_type: int
    seed_index: int
    consumed_env_ids: set[int] = field(default_factory=set)


class ResetPairedMasses(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        pool = load_reset_pool(str(cfg.params["pool_path"]))
        self._pool = {
            "object_pose_env": pool.object_pose_env.to(env.device),
            "arm2_pregrasp_qpos": pool.arm2_pregrasp_qpos.to(env.device),
            "arm2_grasp_qpos": pool.arm2_grasp_qpos.to(env.device),
            "arm2_lift_qpos": pool.arm2_lift_qpos.to(env.device),
            "hand_open_qpos6": pool.hand_open_qpos6.to(env.device),
            "hand_closed_qpos6": pool.hand_closed_qpos6.to(env.device),
            "approach_distance_m": pool.approach_distance_m.to(env.device),
        }
        self._pool_size = pool.count

        robot: Articulation = env.scene["robot"]
        self._arm2_joint_ids, _ = robot.find_joints(list(ARM2_JOINT_NAMES), preserve_order=True)
        self._hand_joint_ids, _ = robot.find_joints(list(RIGHT_HAND_ALL_JOINTS), preserve_order=True)

        self._object_order = tuple(cfg.params.get("object_order", OBJECT_ORDER))
        pool_ids = pool.object_ids
        unknown = set(pool_ids) - set(self._object_order)
        if unknown:
            raise ValueError(f"Reset pool contains unknown objects: {sorted(unknown)}")
        env_ids = torch.arange(env.num_envs, device=env.device)
        self._env_object = env_ids % len(self._object_order)
        # Complete one pass over every object before moving to the next mass.
        # This covers every tier once num_envs >= num_objects * num_mass_levels,
        # even when the number of objects is divisible by the number of tiers.
        levels = tuple(cfg.params.get("mass_levels_kg", MASS_LEVELS_KG))
        if not levels or any(mass <= 0 for mass in levels) or len(set(levels)) != len(levels):
            raise ValueError("mass_levels_kg must contain unique positive masses")
        self._num_mass_levels = len(levels)
        self._env_mass_index = (env_ids // len(self._object_order)) % self._num_mass_levels
        mass_levels = torch.tensor(levels, dtype=torch.float32, device=env.device)
        env._a2d_target_mass_kg = mass_levels[self._env_mass_index]
        env._a2d_normalized_mass = torch.log2(env._a2d_target_mass_kg / 0.10)
        env._a2d_object_index = self._env_object.clone()
        self._mass_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._deterministic_seed_cycle = False

        entries = json.loads(
            Path(cfg.params["pool_path"]).read_text(encoding="utf-8")
        )["entries"]
        self._compatible_groups: list[list[torch.Tensor]] = []
        for object_id in self._object_order:
            taxonomy_groups = []
            for grasp_type in range(3):
                indices = [
                    index
                    for index, entry in enumerate(entries)
                    if entry["object_id"] == object_id
                    and grasp_type in entry["compatible_grasp_types"]
                ]
                if not indices:
                    raise ValueError(
                        f"Object {object_id} has no compatible seed for grasp type {grasp_type}"
                    )
                taxonomy_groups.append(
                    torch.tensor(indices, dtype=torch.long, device=env.device)
                )
            self._compatible_groups.append(taxonomy_groups)

        self._num_objects = len(self._object_order)
        env_ids = torch.arange(env.num_envs, device=env.device)
        replicas = env_ids // (self._num_mass_levels * self._num_objects)
        group_ids = replicas * self._num_objects + self._env_object
        unique_groups, counts = torch.unique(group_ids, return_counts=True)
        self._group_expected_count = {
            int(group): int(count)
            for group, count in zip(unique_groups.cpu(), counts.cpu())
        }
        incomplete = {
            group: count
            for group, count in self._group_expected_count.items()
            if count != self._num_mass_levels
        }
        if incomplete:
            raise ValueError(
                "Paired reset requires complete mass groups; use num_envs as a "
                f"multiple of {self._num_mass_levels} * {self._num_objects}. "
                f"Incomplete groups: {incomplete}"
            )
        self._env_group = group_ids
        self._episode_ordinal = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
        self._paired_assignments: dict[tuple[int, int], _PairedAssignment] = {}
        self._compatible_group_lists = [
            [group.detach().cpu().tolist() for group in taxonomy_groups]
            for taxonomy_groups in self._compatible_groups
        ]


    def __call__(
        self,
        env,
        env_ids: Sequence[int],
        pool_path: str,
        object_position_perturbation_m: float = 0.0,
        object_yaw_perturbation_rad: float = 0.0,
        grasp_type_probabilities: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3),
        fixed_grasp_type: int = -1,
        reset_arm_to_pregrasp: bool = False,
        deterministic_seed_cycle: bool = False,
        object_order: tuple[str, ...] | None = None,
        mass_levels_kg: tuple[float, ...] = MASS_LEVELS_KG,
    ) -> None:
        del pool_path, object_order, mass_levels_kg
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        self._deterministic_seed_cycle = bool(deterministic_seed_cycle)
        env_ids_tensor = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
        count = int(env_ids_tensor.numel())
        if fixed_grasp_type not in (-1, 0, 1, 2):
            raise ValueError(f"fixed_grasp_type must be -1, 0, 1, or 2, got {fixed_grasp_type}")
        if fixed_grasp_type >= 0:
            grasp_types = torch.full(
                (count,), fixed_grasp_type, dtype=torch.long, device=env.device
            )
        else:
            probabilities = torch.tensor(
                grasp_type_probabilities, dtype=torch.float32, device=env.device
            )
            if probabilities.shape != (3,) or torch.any(probabilities < 0.0):
                raise ValueError("grasp_type_probabilities must contain three non-negative values")
            grasp_types = torch.multinomial(
                probabilities / probabilities.sum(), count, replacement=True
            )
        # Subclasses may use the requested taxonomy to restrict seed sampling.
        self._pending_grasp_types = grasp_types

        sample_indices = self._sample_indices(env, env_ids_tensor, count)

        robot: Articulation = env.scene["robot"]
        target: RigidObject = env.scene["target"]

        object_pose = self._pool["object_pose_env"][sample_indices].clone()
        if object_position_perturbation_m > 0.0:
            object_pose[:, :2] += (
                2.0 * torch.rand((count, 2), device=env.device) - 1.0
            ) * float(object_position_perturbation_m)
        if object_yaw_perturbation_rad > 0.0:
            yaw = (
                2.0 * torch.rand(count, device=env.device) - 1.0
            ) * float(object_yaw_perturbation_rad)
            zeros = torch.zeros_like(yaw)
            yaw_quat = quat_from_euler_xyz(zeros, zeros, yaw)
            object_pose[:, 3:7] = quat_mul(yaw_quat, object_pose[:, 3:7])
        object_pose[:, :3] += env.scene.env_origins[env_ids_tensor]

        object_state = torch.zeros((count, 13), dtype=torch.float32, device=env.device)
        object_state[:, :7] = object_pose
        target.write_root_state_to_sim(object_state, env_ids=env_ids_tensor)

        joint_pos = robot.data.default_joint_pos[env_ids_tensor].clone()
        joint_vel = torch.zeros_like(joint_pos)
        arm2_pregrasp = self._pool["arm2_pregrasp_qpos"][sample_indices]
        arm2_grasp = self._pool["arm2_grasp_qpos"][sample_indices]
        hand_open = self._pool["hand_open_qpos6"][sample_indices]
        hand_closed = self._pool["hand_closed_qpos6"][sample_indices]
        joint_pos[:, self._arm2_joint_ids] = (
            arm2_pregrasp if reset_arm_to_pregrasp else arm2_grasp
        )
        joint_pos[:, self._hand_joint_ids] = expand_active_hand_targets(hand_open)
        robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids_tensor)
        robot.set_joint_position_target(joint_pos, env_ids=env_ids_tensor)

        env._a2d_reset_sample_index[env_ids_tensor] = sample_indices
        env._a2d_arm2_pregrasp_qpos[env_ids_tensor] = arm2_pregrasp
        env._a2d_arm2_grasp_qpos[env_ids_tensor] = arm2_grasp
        env._a2d_arm2_lift_qpos[env_ids_tensor] = self._pool["arm2_lift_qpos"][sample_indices]
        env._a2d_hand_open_qpos6[env_ids_tensor] = hand_open
        env._a2d_hand_closed_qpos6[env_ids_tensor] = hand_closed
        env._a2d_grasp_type[env_ids_tensor] = grasp_types
        env._a2d_required_finger_mask[env_ids_tensor] = env._a2d_goal_required_finger_masks[grasp_types]
        env._a2d_minimum_contact_fraction[env_ids_tensor] = (
            env._a2d_goal_minimum_contact_fractions[grasp_types]
        )
        env._a2d_object_spawn_pos_w[env_ids_tensor] = object_pose[:, :3]

        if hasattr(env, "_a2d_success_hold_steps"):
            env._a2d_success_hold_steps[env_ids_tensor] = 0
        self._initialize_masses(env, env_ids_tensor)


    def _initialize_masses(self, env, env_ids: torch.Tensor) -> None:
        pending = env_ids[~self._mass_initialized[env_ids]]
        if pending.numel() == 0:
            return
        target = env.scene["target"]
        desired = env._a2d_target_mass_kg[pending, None]
        current_mass = target.data.body_mass.torch[pending].clone()
        current_inertia = target.data.body_inertia.torch[pending].clone()
        target.set_masses_index(masses=desired, env_ids=pending)
        target.set_inertias_index(
            inertias=current_inertia * (desired / current_mass).unsqueeze(-1),
            env_ids=pending,
        )
        self._mass_initialized[pending] = True


    def _sample_indices(self, env, env_ids: torch.Tensor, count: int) -> torch.Tensor:
        del env
        env_id_values = env_ids.detach().cpu().tolist()
        object_values = self._env_object[env_ids].detach().cpu().tolist()
        group_values = self._env_group[env_ids].detach().cpu().tolist()
        ordinal_values = self._episode_ordinal[env_ids].detach().cpu().tolist()
        grasp_type_values = self._pending_grasp_types.detach().cpu().tolist()
        sample_values: list[int] = []
        for local_index, env_id in enumerate(env_id_values):
            object_index = int(object_values[local_index])
            group_id = int(group_values[local_index])
            ordinal = int(ordinal_values[local_index])
            key = (group_id, ordinal)
            assignment = self._paired_assignments.get(key)
            if assignment is None:
                grasp_type = int(grasp_type_values[local_index])
                compatible = self._compatible_group_lists[object_index][grasp_type]
                if self._deterministic_seed_cycle:
                    seed_index = compatible[ordinal % len(compatible)]
                else:
                    draw = int(torch.randint(len(compatible), (1,)).item())
                    seed_index = compatible[draw]
                assignment = _PairedAssignment(
                    grasp_type=grasp_type,
                    seed_index=seed_index,
                )
                self._paired_assignments[key] = assignment

            # _pending_grasp_types aliases the tensor later applied by taxonomy reset,
            # so the in-place update synchronizes the taxonomy as well as seed.
            grasp_type_values[local_index] = assignment.grasp_type
            sample_values.append(assignment.seed_index)
            assignment.consumed_env_ids.add(env_id)

            expected = self._group_expected_count[group_id]
            if len(assignment.consumed_env_ids) >= expected:
                del self._paired_assignments[key]
        self._pending_grasp_types[:] = torch.tensor(
            grasp_type_values,
            dtype=torch.long,
            device=env_ids.device,
        )
        self._episode_ordinal[env_ids] += 1
        return torch.tensor(sample_values, dtype=torch.long, device=env_ids.device)
