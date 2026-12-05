"""Contact geometry and pose results used by the Placo hand solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def _normalize(vector: Sequence[float], eps: float = 1e-12) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm <= eps:
        return np.zeros(3, dtype=np.float64)
    return vector / norm


def _link_point_with_local_offset(
    fk_result,
    link_name: str,
    local_offset: Sequence[float] | None,
) -> np.ndarray:
    if local_offset is None:
        local_offset = (0.0, 0.0, 0.0)
    offset = np.asarray(local_offset, dtype=np.float64).reshape(3)
    link_tf = fk_result.link_transforms[link_name]
    return link_tf[:3, :3] @ offset + link_tf[:3, 3]


def _project_axis_to_plane(
    axis: Sequence[float],
    normal: Sequence[float],
    eps: float = 1e-12,
) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    normal = _normalize(normal, eps)
    projected = axis - np.dot(axis, normal) * normal
    return _normalize(projected, eps)


def _choose_reference_axis_not_parallel(
    axis: Sequence[float],
    eps: float = 1e-12,
) -> np.ndarray:
    axis = _normalize(axis, eps)
    candidates = [
        np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
        np.asarray([0.0, 1.0, 0.0], dtype=np.float64),
    ]
    for candidate in candidates:
        if np.linalg.norm(np.cross(axis, candidate)) > eps:
            return candidate
    return np.asarray([1.0, 0.0, 0.0], dtype=np.float64)


def _rodrigues_rotation(
    axis: Sequence[float],
    angle_rad: float,
) -> np.ndarray:
    axis = _normalize(axis)
    x, y, z = axis
    c = np.cos(float(angle_rad))
    s = np.sin(float(angle_rad))
    one_minus_c = 1.0 - c
    return np.asarray(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=np.float64,
    )


def _rotation_matrix_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rotation))

    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rotation[2, 1] - rotation[1, 2]) / s
        qy = (rotation[0, 2] - rotation[2, 0]) / s
        qz = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        qw = (rotation[2, 1] - rotation[1, 2]) / s
        qx = 0.25 * s
        qy = (rotation[0, 1] + rotation[1, 0]) / s
        qz = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        qw = (rotation[0, 2] - rotation[2, 0]) / s
        qx = (rotation[0, 1] + rotation[1, 0]) / s
        qy = 0.25 * s
        qz = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        qw = (rotation[1, 0] - rotation[0, 1]) / s
        qx = (rotation[0, 2] + rotation[2, 0]) / s
        qy = (rotation[1, 2] + rotation[2, 1]) / s
        qz = 0.25 * s

    quat = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    return quat / np.linalg.norm(quat)


def _build_grasp_rotation_matrix(
    closing_axis: Sequence[float],
    approach_axis: Sequence[float],
) -> np.ndarray:
    closing_axis = _normalize(closing_axis)
    approach_axis = _project_axis_to_plane(approach_axis, closing_axis)
    side_axis = _normalize(np.cross(approach_axis, closing_axis))
    approach_axis = _normalize(np.cross(closing_axis, side_axis))
    return np.column_stack([closing_axis, side_axis, approach_axis])


@dataclass
class FiveFingerPoseResult:
    target_tip_distance: float
    matched_tip_distance: float
    tip_distance_error: float
    thumb_index: int
    middle_index: int
    q_thumb_axis: float
    q_middle_axis: float
    active_joint_values: dict[str, float]
    full_joint_values: dict[str, float]
    thumb_tip_position_root: np.ndarray
    middle_tip_position_root: np.ndarray
    grasp_center_root: np.ndarray
    grasp_center_world: np.ndarray | None
    closing_axis_root: np.ndarray
    approach_axis_root: np.ndarray
    side_axis_root: np.ndarray
    palm_normal_root: np.ndarray
    closing_axis_world: np.ndarray | None
    approach_axis_world: np.ndarray | None
    side_axis_world: np.ndarray | None
    wrist_rotation_world: np.ndarray | None
    wrist_pose_world: np.ndarray | None
