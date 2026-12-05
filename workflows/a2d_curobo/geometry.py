from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from dexgrasplab.kinematics.hand_tf_ry2 import pose7_to_transform
from dexgrasplab.kinematics.grasp_geometry import (
    _rotation_matrix_to_quat_wxyz,
)
from dexgrasplab.kinematics.robot_config import (
    HAND_URDF_PATH,
    DEFAULT_HAND_ROOT_FRAME as PLACO_HAND_ROOT_FRAME,
)


def _print_pose_line(label: str, pose: np.ndarray) -> None:
    values = np.asarray(pose, dtype=np.float32).reshape(-1)
    if values.size >= 7:
        print(f"  {label}:", values[:7])


def _normalize_vector(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(values))
    if norm <= eps:
        return np.zeros(3, dtype=np.float64)
    return values / norm


def _build_world_vertices(
    vertices_local: np.ndarray,
    object_pose_world: np.ndarray,
) -> np.ndarray:
    transform = pose7_to_transform(object_pose_world)
    return (transform[:3, :3] @ vertices_local.T).T + transform[:3, 3]


def _pose_result_at_wrist_pose(pose_result: Any, wrist_pose_world: np.ndarray) -> Any:
    return replace(
        pose_result,
        wrist_pose_world=np.asarray(wrist_pose_world, dtype=np.float64).reshape(7).copy(),
    )


def _pose_from_transform(transform: np.ndarray, *, dtype=np.float32) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    quat = _rotation_matrix_to_quat_wxyz(transform[:3, :3])
    return np.concatenate([transform[:3, 3], quat], axis=0).astype(dtype)


def _pose_error(
    actual_pose_world: np.ndarray,
    target_pose_world: np.ndarray,
) -> tuple[float, float]:
    actual = np.asarray(actual_pose_world, dtype=np.float64).reshape(7)
    target = np.asarray(target_pose_world, dtype=np.float64).reshape(7)
    position_error = float(np.linalg.norm(actual[:3] - target[:3]))
    actual_quat = actual[3:7] / (np.linalg.norm(actual[3:7]) + 1e-12)
    target_quat = target[3:7] / (np.linalg.norm(target[3:7]) + 1e-12)
    rotation_error = float(
        2.0 * np.arccos(float(np.clip(abs(np.dot(actual_quat, target_quat)), -1.0, 1.0)))
    )
    return position_error, rotation_error


def _offset_pose_along_axis(
    pose_world: np.ndarray, axis_world: np.ndarray, distance_m: float
) -> np.ndarray:
    pose = np.asarray(pose_world, dtype=np.float32).reshape(7).copy()
    pose[:3] += _normalize_vector(axis_world).astype(np.float32) * float(distance_m)
    return pose


def interpolate_pose7(
    start_pose_world: np.ndarray,
    target_pose_world: np.ndarray,
    alpha: float,
) -> np.ndarray:
    start = np.asarray(start_pose_world, dtype=np.float64).reshape(7)
    target = np.asarray(target_pose_world, dtype=np.float64).reshape(7)
    pose = target.copy()
    pose[:3] = (1.0 - float(alpha)) * start[:3] + float(alpha) * target[:3]
    start_quat = start[3:7].copy()
    target_quat = target[3:7].copy()
    if float(np.dot(start_quat, target_quat)) < 0.0:
        target_quat = -target_quat
    quat = (1.0 - float(alpha)) * start_quat + float(alpha) * target_quat
    pose[3:7] = quat / np.linalg.norm(quat)
    return pose.astype(np.float32)


def _world_pose_to_robot_root(
    pose_world: np.ndarray, robot_root_pose_world: np.ndarray | None
) -> np.ndarray:
    if robot_root_pose_world is None:
        return np.asarray(pose_world, dtype=np.float64).reshape(7).copy()
    root_tf = pose7_to_transform(np.asarray(robot_root_pose_world, dtype=np.float64).reshape(7))
    pose_tf = pose7_to_transform(np.asarray(pose_world, dtype=np.float64).reshape(7))
    return _pose_from_transform(np.linalg.inv(root_tf) @ pose_tf, dtype=np.float64)


def _robot_root_pose_to_world(
    pose_root: np.ndarray, robot_root_pose_world: np.ndarray | None
) -> np.ndarray:
    if robot_root_pose_world is None:
        return np.asarray(pose_root, dtype=np.float64).reshape(7).copy()
    root_tf = pose7_to_transform(np.asarray(robot_root_pose_world, dtype=np.float64).reshape(7))
    pose_tf = pose7_to_transform(np.asarray(pose_root, dtype=np.float64).reshape(7))
    return _pose_from_transform(root_tf @ pose_tf, dtype=np.float64)
