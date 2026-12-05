"""cuRobo robot/world configuration, result types, solver caches and frame helpers.

The selected robot profile supplies the active arm and collision spheres.
Waist, body and hand joints are locked while the arm moves.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from curobo.types.base import TensorDeviceType
from curobo.types.robot import RobotConfig
from curobo.geom.sdf.world import CollisionCheckerType
from curobo.geom.types import WorldConfig
from curobo.rollout.cost.pose_cost import PoseCostMetric
from curobo.wrap.reacher.ik_solver import IKSolver
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
from dexgrasplab.kinematics.hand_tf_ry2 import pose7_to_transform
from dexgrasplab.kinematics.grasp_geometry import (
    _rotation_matrix_to_quat_wxyz,
)
from dexgrasplab.kinematics.robot_config import (
    DEFAULT_ARM2_JOINT_NAMES,
    DEFAULT_LOCKED_JOINT_NAMES,
    DEFAULT_LOCKED_JOINT_VALUES,
    DEFAULT_LOCKED_HAND_JOINT_PREFIX,
    DEFAULT_HAND_ROOT_FRAME,
    DEFAULT_ARM2_EEF_FRAME,
    COLLISION_LINK_NAMES,
    COLLISION_SPHERES,
    SELF_COLLISION_IGNORE,
)


LOCKED_HAND_JOINT_QUANTIZATION_RAD = 0.05
LOCKED_KEY_DECIMALS = 6


def _is_locked_hand_joint(
    joint_name: str, hand_joint_prefix: str = DEFAULT_LOCKED_HAND_JOINT_PREFIX
) -> bool:
    return str(joint_name).startswith(hand_joint_prefix)


def _snap_locked_joint_value(
    joint_name: str, joint_value: float, hand_joint_prefix: str = DEFAULT_LOCKED_HAND_JOINT_PREFIX
) -> float:
    value = float(joint_value)
    if _is_locked_hand_joint(joint_name, hand_joint_prefix):
        quantum = float(LOCKED_HAND_JOINT_QUANTIZATION_RAD)
        if quantum > 0.0:
            value = round(value / quantum) * quantum
    return float(value)


def _format_counts(counts: Mapping[str, int], limit: int = 8) -> str:
    if not counts:
        return "{}"
    items = sorted(
        ((str(name), int(count)) for name, count in counts.items()),
        key=lambda item: (-item[1], item[0]),
    )
    body = ", ".join(f"{name}:{count}" for name, count in items[: int(limit)])
    if len(items) > int(limit):
        body += f", ...(+{len(items) - int(limit)})"
    return "{" + body + "}"


def _format_distribution(values: Sequence[float], *, scale: float = 1.0, precision: int = 4) -> str:
    array = np.asarray([float(value) for value in values], dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)] * float(scale)
    if array.size == 0:
        return "n=0"
    fmt = f"{{:.{int(precision)}f}}"
    return (
        f"n={array.size} "
        f"min={fmt.format(float(np.min(array)))} "
        f"med={fmt.format(float(np.median(array)))} "
        f"p90={fmt.format(float(np.quantile(array, 0.90)))} "
        f"max={fmt.format(float(np.max(array)))}"
    )


def _print_motion_plan_batch_diagnostics(
    label: str,
    plans: Sequence[Arm2MotionPlanResult],
    *,
    solve_orientation: bool,
    world_model_enabled: bool,
    extra: str = "",
) -> None:
    plan_list = list(plans)
    total = len(plan_list)
    success_count = sum(bool(getattr(plan, "success", False)) for plan in plan_list)
    with_paths = sum(plan.trajectory.size > 0 for plan in plan_list)
    statuses = Counter(str(getattr(plan, "status", "")) or "OK" for plan in plan_list)
    pose_tol_fail = sum(
        str(getattr(plan, "status", "")).startswith("POSE_TOL_FAIL") for plan in plan_list
    )
    extra_text = f" {extra}" if extra else ""
    print(
        f"[a2d-curobo] {label} diagnostics "
        f"batch={total} success={success_count}/{total} with_paths={with_paths}/{total} "
        f"pose_tol_fail={pose_tol_fail} solve_orientation={bool(solve_orientation)} "
        f"world={bool(world_model_enabled)} status_counts={_format_counts(statuses)}"
        f"{extra_text}"
    )
    print(
        f"[a2d-curobo] {label} pose_error "
        f"pos_m={_format_distribution([getattr(plan, 'pos_err_m', float('nan')) for plan in plan_list])} "
        f"rot_deg={_format_distribution([getattr(plan, 'rot_err_rad', float('nan')) for plan in plan_list], scale=180.0 / np.pi, precision=2)}"
    )
    selected_pos = [getattr(plan, "selected_goal_pos_err_m", float("nan")) for plan in plan_list]
    selected_rot = [getattr(plan, "selected_goal_rot_err_rad", float("nan")) for plan in plan_list]
    if np.any(np.isfinite(np.asarray(selected_pos, dtype=np.float64))) or np.any(
        np.isfinite(np.asarray(selected_rot, dtype=np.float64))
    ):
        print(
            f"[a2d-curobo] {label} selected_goal_error "
            f"pos_m={_format_distribution(selected_pos)} "
            f"rot_deg={_format_distribution(selected_rot, scale=180.0 / np.pi, precision=2)}"
        )


TABLE_WORLD_SIZE_M = 3.0
TABLE_WORLD_THICKNESS_M = 0.08
TABLE_WORLD_TOP_MARGIN_M = 0.002
OBJECT_WORLD_BUFFER_M = 0.005
TABLE_COLLISION_ACTIVATION_DISTANCE_M = 0.010
ROBOT_COLLISION_SPHERE_BUFFER_M = 0.004
# Robot body keep-out in base_link (root) frame.  These boxes are static because
# waist/body are locked during arm2 planning.  Dimensions come from the actual
# collision meshes (base_link_collisions.obj bbox = central column/torso,
# body_link_collisions.obj bbox = chest housing in front of the shoulder), so
# this is geometry-derived, not guessed.
BODY_KEEPOUT_ENABLED = True
BODY_KEEPOUT_BUFFER_M = 0.01
# (center_xyz, dims_xyz) in root frame.
BODY_KEEPOUT_BOXES_ROOT: tuple[
    tuple[tuple[float, float, float], tuple[float, float, float]], ...
] = (((0.0, 0.0, 0.658), (0.599, 0.448, 1.304)),)
ARM2_NULL_SPACE_WEIGHT = [8.0, 2.0, 3.0, 1.0, 3.5, 2.2, 1.0]
ARM2_CSPACE_DISTANCE_WEIGHT = [10.0, 3.0, 3.0, 1.2, 3.5, 2.5, 1.2]
ARM2_IK_GOAL_PLAN_TRIALS = 3
ARM2_IK_GOAL_RANKED_CANDIDATES = 8
ARM2_JOINT_GOAL_BATCH_CAPACITY = 64
ARM2_BRANCH_MAX_GOAL_DELTA_RAD = float(np.deg2rad(150.0))
ARM2_BRANCH_MAX_PATH_EXCURSION_RAD = float(np.deg2rad(180.0))
ARM2_BRANCH_MAX_PATH_LENGTH_RAD = 9.0
ARM2_POSITION_ONLY_MAX_GOAL_ROT_ERR_RAD = np.deg2rad(45.0)
ARM2_POSITION_ONLY_ORIENTATION_WEIGHT = 0.25


@dataclass(frozen=True)
class Arm2IKGoalProbeResult:
    """IK screening result for the locked hand pose.

    Batch probing uses MotionGen's IK solver and its configured collision world.
    A successful endpoint does not establish collision-free path feasibility.
    """

    success: bool
    arm2_joint_names: tuple[str, ...]
    selected_goal_joint_values: np.ndarray | None
    selected_goal_pos_err_m: float
    selected_goal_rot_err_rad: float
    status: str
    ranked_goal_joint_values: np.ndarray | None = None


@dataclass(frozen=True)
class Arm2MotionPlanResult:
    success: bool
    arm2_joint_names: tuple[str, ...]
    trajectory: np.ndarray
    final_pose_world: np.ndarray
    pos_err_m: float
    rot_err_rad: float
    status: str
    interpolation_dt_s: float = 0.0
    used_graph: bool = False
    attempts: int = 1
    trajopt_attempts: int = 0
    solve_time: float = 0.0
    ik_time: float = 0.0
    graph_time: float = 0.0
    trajopt_time: float = 0.0
    start_joint_values: np.ndarray | None = None
    selected_goal_joint_values: np.ndarray | None = None
    selected_goal_pos_err_m: float = float("nan")
    selected_goal_rot_err_rad: float = float("nan")
    mode: str = "pose_motion_gen"


class CuroboBackend:
    """Robot/world configuration, solver caches, frames and forward kinematics."""

    def __init__(
        self,
        robot_urdf_path: str | Path,
        arm2_joint_names: Sequence[str] = DEFAULT_ARM2_JOINT_NAMES,
        locked_joint_names: Sequence[str] = DEFAULT_LOCKED_JOINT_NAMES,
        base_link: str = "base_link",
        hand_root_frame: str = DEFAULT_HAND_ROOT_FRAME,
        arm2_eef_frame: str = DEFAULT_ARM2_EEF_FRAME,
        num_seeds: int = 32,
        position_threshold_m: float = 0.005,
        rotation_threshold_rad: float = 0.05,
        joint_limits_by_name: Mapping[str, tuple[float, float]] | None = None,
        use_cuda_graph: bool = False,
        use_motion_gen_cuda_graph: bool = False,
        *,
        locked_joint_defaults: Mapping[str, float] = DEFAULT_LOCKED_JOINT_VALUES,
        locked_hand_joint_prefix: str = DEFAULT_LOCKED_HAND_JOINT_PREFIX,
        collision_link_names: Sequence[str] = COLLISION_LINK_NAMES,
        collision_spheres: Mapping[str, list[dict[str, object]]] = COLLISION_SPHERES,
        self_collision_ignore: Mapping[str, Sequence[str]] = SELF_COLLISION_IGNORE,
    ) -> None:
        self.robot_urdf_path = Path(robot_urdf_path)
        self.arm2_joint_names = tuple(str(name) for name in arm2_joint_names)
        self.locked_joint_names = tuple(str(name) for name in locked_joint_names)
        self.base_link = str(base_link)
        self.locked_joint_defaults = dict(locked_joint_defaults)
        self.locked_hand_joint_prefix = str(locked_hand_joint_prefix)
        self.collision_link_names = tuple(collision_link_names)
        self.collision_spheres = deepcopy(collision_spheres)
        self.self_collision_ignore = deepcopy(self_collision_ignore)
        self.hand_root_frame = str(hand_root_frame)
        self.arm2_eef_frame = str(arm2_eef_frame)
        self.num_seeds = int(num_seeds)
        self.position_threshold_m = float(position_threshold_m)
        self.rotation_threshold_rad = float(rotation_threshold_rad)
        self.joint_limits_by_name = (
            {
                str(name): (float(limits[0]), float(limits[1]))
                for name, limits in joint_limits_by_name.items()
            }
            if joint_limits_by_name is not None
            else {}
        )
        self.use_cuda_graph = bool(use_cuda_graph)
        self.use_motion_gen_cuda_graph = bool(use_motion_gen_cuda_graph)
        self.position_only_max_goal_rot_err_rad = float(ARM2_POSITION_ONLY_MAX_GOAL_ROT_ERR_RAD)

        self.tensor_args = TensorDeviceType()
        self._motion_gen: MotionGen | None = None
        self._motion_gen_cache: OrderedDict[tuple, MotionGen] = OrderedDict()
        self._motion_gen_cache_key: (
            tuple[
                tuple[float, ...],
                bool,
                tuple[tuple[str, float, float], ...],
            ]
            | None
        ) = None

    def _locked_joint_values(self, joint_values_by_name: Mapping[str, float]) -> dict[str, float]:
        values: dict[str, float] = {}
        for joint_name in self.locked_joint_names:
            if joint_name in self.locked_joint_defaults:
                values[joint_name] = float(self.locked_joint_defaults[joint_name])
            else:
                values[joint_name] = _snap_locked_joint_value(
                    joint_name,
                    joint_values_by_name.get(joint_name, 0.0),
                    self.locked_hand_joint_prefix,
                )
        return values

    def _locked_key(self, locked_joint_values: Mapping[str, float]) -> tuple[float, ...]:
        return tuple(
            round(float(locked_joint_values[name]), LOCKED_KEY_DECIMALS)
            for name in self.locked_joint_names
        )

    def _robot_config(self, locked_joint_values: Mapping[str, float]) -> dict:
        return {
            "kinematics": {
                "use_usd_kinematics": False,
                "urdf_path": str(self.robot_urdf_path),
                "asset_root_path": str(self.robot_urdf_path.parent),
                "base_link": self.base_link,
                "ee_link": self.hand_root_frame,
                "link_names": list(
                    dict.fromkeys(
                        [self.hand_root_frame, self.arm2_eef_frame, *self.collision_link_names]
                    )
                ),
                "lock_joints": dict(locked_joint_values),
                "collision_link_names": list(self.collision_link_names),
                "collision_spheres": self.collision_spheres,
                "collision_sphere_buffer": ROBOT_COLLISION_SPHERE_BUFFER_M,
                "self_collision_ignore": self.self_collision_ignore,
                "self_collision_buffer": {},
                "mesh_link_names": [],
                "cspace": {
                    "joint_names": list(self.arm2_joint_names),
                    "retract_config": [0.0] * len(self.arm2_joint_names),
                    "null_space_weight": list(ARM2_NULL_SPACE_WEIGHT),
                    "cspace_distance_weight": list(ARM2_CSPACE_DISTANCE_WEIGHT),
                    "max_jerk": 500.0,
                    "max_acceleration": 15.0,
                    "position_limit_clip": 0.0,
                },
            }
        }

    def _robot_config_for_locked_joints(
        self,
        locked_joint_values: Mapping[str, float],
        joint_limits_by_name: Mapping[str, tuple[float, float]] | None = None,
    ) -> RobotConfig:
        robot_config = RobotConfig.from_dict(
            self._robot_config(locked_joint_values), self.tensor_args
        )
        limits_by_name = (
            self.joint_limits_by_name if joint_limits_by_name is None else joint_limits_by_name
        )
        if not limits_by_name:
            return robot_config

        joint_limits = robot_config.kinematics.kinematics_config.joint_limits
        for joint_index, joint_name in enumerate(joint_limits.joint_names):
            if joint_name not in limits_by_name:
                continue
            lower, upper = limits_by_name[joint_name]
            joint_limits.position[0, joint_index] = float(lower)
            joint_limits.position[1, joint_index] = float(upper)
        return robot_config


    def _table_world_model(
        self,
        table_height_world: float | None,
        robot_root_pose_world: Sequence[float] | None,
        object_bbox_world: Sequence[Sequence[float]] | None = None,
        object_bbox_buffer_m: float | None = OBJECT_WORLD_BUFFER_M,
    ) -> WorldConfig | None:
        cuboids: dict[str, dict[str, object]] = {}
        if table_height_world is not None and np.isfinite(float(table_height_world)):
            table_pose_world = np.asarray(
                [
                    0.0,
                    0.0,
                    float(table_height_world)
                    + TABLE_WORLD_TOP_MARGIN_M
                    - 0.5 * TABLE_WORLD_THICKNESS_M,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )
            table_pose_root = self._world_pose_to_root(table_pose_world, robot_root_pose_world)
            cuboids["table"] = {
                "dims": [
                    TABLE_WORLD_SIZE_M,
                    TABLE_WORLD_SIZE_M,
                    TABLE_WORLD_THICKNESS_M,
                ],
                "pose": table_pose_root.tolist(),
            }

        if object_bbox_world is not None:
            bbox = np.asarray(object_bbox_world, dtype=np.float64).reshape(2, 3)
            object_buffer_m = (
                OBJECT_WORLD_BUFFER_M
                if object_bbox_buffer_m is None
                else float(object_bbox_buffer_m)
            )
            object_buffer_m = max(0.0, object_buffer_m)
            bbox_min = bbox[0] - object_buffer_m
            bbox_max = bbox[1] + object_buffer_m
            dims = np.maximum(bbox_max - bbox_min, 1e-3)
            center = 0.5 * (bbox_min + bbox_max)
            if np.all(np.isfinite(dims)) and np.all(np.isfinite(center)):
                object_pose_world = np.asarray(
                    [center[0], center[1], center[2], 1.0, 0.0, 0.0, 0.0],
                    dtype=np.float64,
                )
                object_pose_root = self._world_pose_to_root(
                    object_pose_world, robot_root_pose_world
                )
                cuboids["target_object"] = {
                    "dims": dims.tolist(),
                    "pose": object_pose_root.tolist(),
                }

        if BODY_KEEPOUT_ENABLED:
            for box_index, (center, dims) in enumerate(BODY_KEEPOUT_BOXES_ROOT):
                buffered_dims = [float(d) + 2.0 * BODY_KEEPOUT_BUFFER_M for d in dims]
                cuboids[f"body_keepout_{box_index}"] = {
                    "dims": buffered_dims,
                    "pose": [
                        float(center[0]),
                        float(center[1]),
                        float(center[2]),
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                }

        if not cuboids:
            return None
        return WorldConfig.from_dict({"cuboid": cuboids})

    def _motion_gen_for_locked_joints(
        self,
        locked_joint_values: Mapping[str, float],
        world_model: WorldConfig | None = None,
        joint_limits_by_name: Mapping[str, tuple[float, float]] | None = None,
    ) -> MotionGen:
        locked_key = self._locked_key(locked_joint_values)
        limit_key = tuple(
            (name, round(float(lower), 4), round(float(upper), 4))
            for name, (lower, upper) in sorted((joint_limits_by_name or {}).items())
        )
        cache_key = (locked_key, world_model is not None, limit_key)
        if cache_key in self._motion_gen_cache:
            self._motion_gen = self._motion_gen_cache[cache_key]
            self._motion_gen_cache_key = cache_key
            self._motion_gen_cache.move_to_end(cache_key)
            if world_model is not None:
                self._motion_gen.update_world(world_model)
            return self._motion_gen

        motion_config = MotionGenConfig.load_from_robot_config(
            self._robot_config_for_locked_joints(locked_joint_values, joint_limits_by_name),
            world_model,
            tensor_args=self.tensor_args,
            num_ik_seeds=self.num_seeds,
            num_graph_seeds=1,
            num_trajopt_seeds=4,
            num_batch_trajopt_seeds=1,
            position_threshold=self.position_threshold_m,
            rotation_threshold=self.rotation_threshold_rad,
            cspace_threshold=0.005,
            trajopt_tsteps=32,
            interpolation_steps=320,
            interpolation_dt=1.0 / 60.0,
            use_cuda_graph=self.use_cuda_graph,
            collision_checker_type=CollisionCheckerType.PRIMITIVE,
            collision_cache={"obb": 8},
            collision_activation_distance=TABLE_COLLISION_ACTIVATION_DISTANCE_M,
            self_collision_check=True,
            self_collision_opt=True,
            evaluate_interpolated_trajectory=True,
        )
        if self.use_motion_gen_cuda_graph:
            # Single-query joint-space planning has a fixed shape; batch IK does not.
            for trajopt in (
                motion_config.js_trajopt_solver,
                motion_config.finetune_js_trajopt_solver,
            ):
                trajopt.use_cuda_graph = True
                for optimizer in trajopt.solver.optimizers:
                    optimizer.use_cuda_graph = True
        self._motion_gen = MotionGen(motion_config)
        self._motion_gen_cache_key = cache_key
        # Keep both exact configurations when locked joints fluctuate between them.
        self._motion_gen_cache[cache_key] = self._motion_gen
        if len(self._motion_gen_cache) > 2:
            self._motion_gen_cache.popitem(last=False)
        return self._motion_gen

    def _arm2_seed(self, joint_values_by_name: Mapping[str, float]) -> np.ndarray:
        return np.asarray(
            [float(joint_values_by_name.get(name, 0.0)) for name in self.arm2_joint_names],
            dtype=np.float32,
        )

    def _root_transform(self, robot_root_pose_world: Sequence[float] | None) -> np.ndarray:
        if robot_root_pose_world is None:
            return np.eye(4, dtype=np.float64)
        root_pose = np.asarray(robot_root_pose_world, dtype=np.float64).reshape(-1)
        if root_pose.size < 7:
            return np.eye(4, dtype=np.float64)
        return pose7_to_transform(root_pose[:7])

    def _world_pose_to_root(
        self, pose_world: Sequence[float], robot_root_pose_world: Sequence[float] | None
    ) -> np.ndarray:
        pose_world_tf = pose7_to_transform(np.asarray(pose_world, dtype=np.float64).reshape(7))
        pose_root_tf = np.linalg.inv(self._root_transform(robot_root_pose_world)) @ pose_world_tf
        return self._pose_from_transform(pose_root_tf)

    def _root_pose_to_world(
        self, pose_root: Sequence[float], robot_root_pose_world: Sequence[float] | None
    ) -> np.ndarray:
        pose_world_tf = self._root_transform(robot_root_pose_world) @ pose7_to_transform(
            np.asarray(pose_root, dtype=np.float64).reshape(7)
        )
        return self._pose_from_transform(pose_world_tf)

    def _pose_from_transform(self, transform: np.ndarray) -> np.ndarray:
        transform = np.asarray(transform, dtype=np.float64).reshape(4, 4)
        quat = _rotation_matrix_to_quat_wxyz(transform[:3, :3])
        return np.concatenate([transform[:3, 3], quat], axis=0).astype(np.float64)

    def _pose_error(self, actual_pose: np.ndarray, target_pose: np.ndarray) -> tuple[float, float]:
        pos_err = float(np.linalg.norm(actual_pose[:3] - target_pose[:3]))
        actual_quat = np.asarray(actual_pose[3:7], dtype=np.float64)
        target_quat = np.asarray(target_pose[3:7], dtype=np.float64)
        actual_quat = actual_quat / (np.linalg.norm(actual_quat) + 1e-12)
        target_quat = target_quat / (np.linalg.norm(target_quat) + 1e-12)
        cos_half = float(np.clip(abs(np.dot(actual_quat, target_quat)), -1.0, 1.0))
        return pos_err, 2.0 * float(np.arccos(cos_half))

    def _partial_pose_metric(self, orientation_weight: float | None = None) -> PoseCostMetric:
        if orientation_weight is None:
            orientation_weight = ARM2_POSITION_ONLY_ORIENTATION_WEIGHT
        rot_weight = max(0.0, float(orientation_weight))
        return PoseCostMetric(
            reach_partial_pose=True,
            reach_vec_weight=self.tensor_args.to_device(
                [rot_weight, rot_weight, rot_weight, 1.0, 1.0, 1.0]
            ),
        )

    def _fk_pose_root(
        self, solver: IKSolver, arm2_qpos7: np.ndarray, link_name: str | None = None
    ) -> np.ndarray:
        q = torch.as_tensor(
            np.asarray(arm2_qpos7, dtype=np.float32).reshape(1, len(self.arm2_joint_names)),
            device=self.tensor_args.device,
            dtype=self.tensor_args.dtype,
        )
        kin_state = solver.kinematics.get_state(q, link_name=link_name)
        position = kin_state.ee_position.detach().reshape(-1, 3)[0].cpu().numpy()
        quaternion = kin_state.ee_quaternion.detach().reshape(-1, 4)[0].cpu().numpy()
        return np.concatenate([position, quaternion], axis=0).astype(np.float64)
