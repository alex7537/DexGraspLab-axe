from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from dexgrasplab.kinematics.antipodal_sampler import AntipodalSampler
from dexgrasplab.kinematics.hand_kinematics import HandKinematics
from dexgrasplab.kinematics.hand_proxy_collision_checker import (
    HandProxyCollisionChecker,
)
from workflows.a2d_curobo.actions import extract_hand_qpos6
from workflows.a2d_curobo.config import (
    MAX_VALID_OBJECT_BBOX_Z_M,
    MIN_VALID_OBJECT_BBOX_Z_M,
    THUMB_FIRST_JOINT_NAME,
)
from workflows.a2d_curobo.geometry import (
    HAND_URDF_PATH,
    _build_world_vertices,
    _print_pose_line,
)
from workflows.a2d_curobo.hand_data import normalize_hand_gt_data, select_object_name
from workflows.a2d_curobo.types import SceneContext

if TYPE_CHECKING:
    from dexgrasplab.kinematics.hand_ik_placo import (
        PlacoHandIKSolver,
    )


_OBJECT_LOCAL_SAMPLER_CACHE: dict[str, AntipodalSampler] = {}
_OBJECT_LOCAL_SAMPLER_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class SharedHandResources:
    hand_kinematics: HandKinematics
    hand_solver: PlacoHandIKSolver | None


def _build_shared_hand_resources(
    gt_data: dict,
    *,
    include_solver: bool = True,
) -> SharedHandResources:
    hand_gt_data = normalize_hand_gt_data(gt_data)
    hand_kinematics = HandKinematics.from_gt_data(hand_gt_data)
    hand_solver = None
    if include_solver:
        from dexgrasplab.kinematics.hand_ik_placo import (
            PlacoHandIKSolver,
        )

        hand_solver = PlacoHandIKSolver(
            hand_kinematics,
            urdf_path=HAND_URDF_PATH,
        )
    return SharedHandResources(
        hand_kinematics=hand_kinematics,
        hand_solver=hand_solver,
    )


def _object_mesh_cache_key(vertices_local: np.ndarray, faces: np.ndarray) -> str:
    vertices = np.ascontiguousarray(np.asarray(vertices_local, dtype=np.float32).reshape(-1, 3))
    mesh_faces = np.ascontiguousarray(np.asarray(faces, dtype=np.int32).reshape(-1, 3))
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(vertices.shape).encode("ascii"))
    digest.update(vertices.tobytes())
    digest.update(str(mesh_faces.shape).encode("ascii"))
    digest.update(mesh_faces.tobytes())
    return digest.hexdigest()


def _cached_object_local_sampler(
    vertices_local: np.ndarray, faces: np.ndarray
) -> tuple[AntipodalSampler, str]:
    key = _object_mesh_cache_key(vertices_local, faces)
    sampler = _OBJECT_LOCAL_SAMPLER_CACHE.get(key)
    if sampler is None:
        with _OBJECT_LOCAL_SAMPLER_CACHE_LOCK:
            sampler = _OBJECT_LOCAL_SAMPLER_CACHE.get(key)
            if sampler is None:
                sampler = AntipodalSampler(vertices_local, faces)
                _OBJECT_LOCAL_SAMPLER_CACHE[key] = sampler
    return sampler, key


def _table_height_from_gt_data(gt_data: dict, fallback: float) -> float:
    poses = gt_data.get("poses", {})
    for name in ("table_top", "support_table_top"):
        pose = np.asarray(poses.get(name, []), dtype=np.float64).reshape(-1)
        if pose.size >= 3 and np.all(np.isfinite(pose[:3])):
            return float(pose[2])
    return float(fallback)


def _build_scene_context(
    object_name: str,
    observation: dict[str, np.ndarray],
    gt_data: dict,
    shared_hand_resources: SharedHandResources | None = None,
) -> SceneContext:
    object_name = select_object_name(gt_data, object_name or None)
    object_pose_world = np.asarray(gt_data["poses"][object_name], dtype=np.float32).reshape(-1)
    if object_pose_world.size < 7 or not np.all(np.isfinite(object_pose_world[:7])):
        raise RuntimeError(f"Invalid object pose for {object_name}: {object_pose_world}")
    current_robot_root_pose_world = np.asarray(
        observation.get("robot_root_pose_world", []), dtype=np.float32
    ).reshape(-1)
    current_wrist_pose_world = np.asarray(
        observation.get("wrist_pose_world", []), dtype=np.float32
    ).reshape(-1)

    print("[a2d-pose-action-test] object target")
    print("  object:", object_name)
    print("  object_pose_world:", object_pose_world)
    _print_pose_line("current_robot_root_pose_world", current_robot_root_pose_world)
    _print_pose_line("current_wrist_pose_world", current_wrist_pose_world)
    _print_pose_line("current_arm2_eef_pose_world", observation.get("arm2_eef_pose_world", []))

    if shared_hand_resources is None:
        shared_hand_resources = _build_shared_hand_resources(gt_data)
    hand_kinematics = shared_hand_resources.hand_kinematics
    hand_solver = shared_hand_resources.hand_solver
    joint_order = list(hand_kinematics.active_joint_names)
    thumb_joint_index = (
        joint_order.index(THUMB_FIRST_JOINT_NAME) if THUMB_FIRST_JOINT_NAME in joint_order else 0
    )
    open_hand_qpos6 = extract_hand_qpos6(observation)
    if open_hand_qpos6.size < 6:
        raise RuntimeError("Observation has no valid initial right-hand joint state.")

    vertices_local = np.asarray(gt_data["vertices"][object_name], dtype=np.float64)
    faces = np.asarray(gt_data["faces"][object_name], dtype=np.int32)
    object_local_sampler, object_local_sampler_key = _cached_object_local_sampler(
        vertices_local, faces
    )
    vertices_world = _build_world_vertices(
        vertices_local,
        np.asarray(gt_data["poses"][object_name], dtype=np.float64),
    )
    sampler = AntipodalSampler(vertices_world, faces)
    object_bbox_min = vertices_world.min(axis=0)
    object_bbox_max = vertices_world.max(axis=0)
    object_center_world = 0.5 * (object_bbox_min + object_bbox_max)
    object_xy_radius_m = 0.5 * float(np.linalg.norm(object_bbox_max[:2] - object_bbox_min[:2]))
    object_min_z = float(object_bbox_min[2])
    object_max_z = float(object_bbox_max[2])
    if (
        not np.all(np.isfinite(object_bbox_min))
        or not np.all(np.isfinite(object_bbox_max))
        or object_min_z < MIN_VALID_OBJECT_BBOX_Z_M
        or object_max_z > MAX_VALID_OBJECT_BBOX_Z_M
    ):
        raise RuntimeError(
            f"Invalid object bbox for {object_name}: "
            f"bbox_min={object_bbox_min} bbox_max={object_bbox_max} "
            f"pose={object_pose_world[:7]}"
        )
    table_height_world = _table_height_from_gt_data(gt_data, fallback=object_min_z)
    collision_checker = HandProxyCollisionChecker()

    return SceneContext(
        observation=observation,
        current_robot_root_pose_world=current_robot_root_pose_world,
        current_wrist_pose_world=current_wrist_pose_world,
        sampler=sampler,
        hand_solver=hand_solver,
        hand_kinematics=hand_kinematics,
        joint_order=joint_order,
        thumb_joint_index=thumb_joint_index,
        open_hand_qpos6=open_hand_qpos6[:6].copy(),
        collision_checker=collision_checker,
        object_vertices_world=vertices_world.astype(np.float32),
        object_name=object_name,
        object_pose_world=object_pose_world,
        object_center_world=object_center_world.astype(np.float32),
        object_xy_radius_m=object_xy_radius_m,
        object_min_z=object_min_z,
        object_max_z=object_max_z,
        table_height_world=table_height_world,
        object_local_sampler=object_local_sampler,
        object_local_sampler_key=object_local_sampler_key,
    )


def _robot_root_pose_world(observation: dict[str, np.ndarray]) -> np.ndarray | None:
    root_pose = np.asarray(observation.get("robot_root_pose_world", []), dtype=np.float32).reshape(
        -1
    )
    if root_pose.size < 7:
        return None
    return root_pose[:7].copy()


def _object_bbox_world(scene: Any) -> np.ndarray:
    vertices = np.asarray(scene.object_vertices_world, dtype=np.float64).reshape(-1, 3)
    return np.stack([vertices.min(axis=0), vertices.max(axis=0)], axis=0).astype(np.float64)


def _pose_translation_shift_m(a_pose: np.ndarray, b_pose: np.ndarray) -> float:
    a = np.asarray(a_pose, dtype=np.float32).reshape(-1)
    b = np.asarray(b_pose, dtype=np.float32).reshape(-1)
    if a.size < 3 or b.size < 3:
        return 0.0
    return float(np.linalg.norm(a[:3] - b[:3]))
