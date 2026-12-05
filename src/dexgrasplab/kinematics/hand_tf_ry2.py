"""Hand transform utilities built from scene ground-truth data.

This module only builds the static hand tree and root-relative forward
kinematics. It does not assume any world anchor and does not solve mimic
relations yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


_IDENTITY_TRANSFORM = np.asarray(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass
class HandJointTF:
    name: str
    parent_link_name: str
    child_link_name: str
    axis: np.ndarray
    parent_pose: np.ndarray
    child_pose: np.ndarray
    is_active: bool


@dataclass
class HandTFModel:
    root_link_name: str
    joint_names: list[str]
    active_joint_names: list[str]
    passive_joint_names: list[str]
    link_names: list[str]
    leaf_link_names: list[str]
    joints: dict[str, HandJointTF]
    children_by_link: dict[str, list[str]]
    parent_joint_by_link: dict[str, str]


@dataclass
class HandFKResult:
    root_link_name: str
    joint_values: dict[str, float]
    link_transforms: dict[str, np.ndarray]
    joint_parent_frames: dict[str, np.ndarray]
    joint_child_frames: dict[str, np.ndarray]
    joint_positions: dict[str, np.ndarray]
    link_positions: dict[str, np.ndarray]
    fingertip_transforms: dict[str, np.ndarray]
    fingertip_positions: dict[str, np.ndarray]


def _identity_transform() -> np.ndarray:
    return _IDENTITY_TRANSFORM.copy()


def _quat_wxyz_to_matrix(quat_wxyz: Sequence[float]) -> np.ndarray:
    qw, qx, qy, qz = np.asarray(quat_wxyz, dtype=np.float64)
    quat = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    quat = quat / np.linalg.norm(quat)
    qw, qx, qy, qz = quat

    return np.asarray(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def pose7_to_transform(pose7: Sequence[float]) -> np.ndarray:
    pose7 = np.asarray(pose7, dtype=np.float64)
    transform = _identity_transform()
    transform[:3, :3] = _quat_wxyz_to_matrix(pose7[3:7])
    transform[:3, 3] = pose7[:3]
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse = _identity_transform()
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -(rotation.T @ translation)
    return inverse


def axis_angle_to_transform(axis: Sequence[float], angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis_norm = np.linalg.norm(axis)
    if axis_norm == 0.0:
        return _identity_transform()

    axis = axis / axis_norm
    x, y, z = axis
    c = np.cos(float(angle))
    s = np.sin(float(angle))
    one_minus_c = 1.0 - c

    rotation = np.asarray(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=np.float64,
    )

    transform = _identity_transform()
    transform[:3, :3] = rotation
    return transform


def build_hand_tf_model(gt_data: Mapping[str, Any]) -> HandTFModel:
    joint_names = list(gt_data["hand_joint_names"])
    active_joint_names = list(gt_data["hand_active_joint_names"])
    active_joint_name_set = set(active_joint_names)
    passive_joint_names = [name for name in joint_names if name not in active_joint_name_set]
    link_names = list(gt_data["hand_link_names"])
    root_link_name = str(gt_data["hand_root_link_name"])
    joint_parent_links = dict(gt_data["hand_joint_parent_links"])
    joint_child_links = dict(gt_data["hand_joint_child_links"])
    joint_axes = dict(gt_data["hand_joint_axes"])
    joint_local_poses_parent = dict(gt_data["hand_joint_local_poses_parent"])
    joint_local_poses_child = dict(gt_data["hand_joint_local_poses_child"])

    joints: dict[str, HandJointTF] = {}
    children_by_link: dict[str, list[str]] = {link_name: [] for link_name in link_names}
    parent_joint_by_link: dict[str, str] = {}

    for joint_name in joint_names:
        parent_link_name = str(joint_parent_links[joint_name])
        child_link_name = str(joint_child_links[joint_name])
        joint = HandJointTF(
            name=joint_name,
            parent_link_name=parent_link_name,
            child_link_name=child_link_name,
            axis=np.asarray(joint_axes[joint_name], dtype=np.float64),
            parent_pose=pose7_to_transform(joint_local_poses_parent[joint_name]),
            child_pose=pose7_to_transform(joint_local_poses_child[joint_name]),
            is_active=joint_name in active_joint_name_set,
        )
        joints[joint_name] = joint
        children_by_link[parent_link_name].append(joint_name)
        parent_joint_by_link[child_link_name] = joint_name

    leaf_link_names = [
        link_name for link_name in link_names if len(children_by_link.get(link_name, [])) == 0
    ]

    return HandTFModel(
        root_link_name=root_link_name,
        joint_names=joint_names,
        active_joint_names=active_joint_names,
        passive_joint_names=passive_joint_names,
        link_names=link_names,
        leaf_link_names=leaf_link_names,
        joints=joints,
        children_by_link=children_by_link,
        parent_joint_by_link=parent_joint_by_link,
    )


def joint_state_dict_from_array(
    joint_values: Sequence[float],
    joint_names_in_state_order: Sequence[str],
) -> dict[str, float]:
    joint_values = np.asarray(joint_values, dtype=np.float64).reshape(-1)
    return {
        joint_name: float(joint_values[index])
        for index, joint_name in enumerate(joint_names_in_state_order)
    }


def compute_root_relative_fk(
    model: HandTFModel,
    joint_values_by_name: Mapping[str, float],
) -> HandFKResult:
    link_transforms: dict[str, np.ndarray] = {
        model.root_link_name: _identity_transform(),
    }
    joint_parent_frames: dict[str, np.ndarray] = {}
    joint_child_frames: dict[str, np.ndarray] = {}
    joint_positions: dict[str, np.ndarray] = {}

    queue = [model.root_link_name]
    while queue:
        current_link_name = queue.pop(0)
        current_link_transform = link_transforms[current_link_name]

        for joint_name in model.children_by_link.get(current_link_name, []):
            joint = model.joints[joint_name]
            joint_value = float(joint_values_by_name.get(joint_name, 0.0))

            parent_joint_frame = current_link_transform @ joint.parent_pose
            joint_motion = axis_angle_to_transform(joint.axis, joint_value)
            child_link_transform = parent_joint_frame @ joint_motion @ invert_transform(joint.child_pose)
            child_joint_frame = child_link_transform @ joint.child_pose

            joint_parent_frames[joint_name] = parent_joint_frame
            joint_child_frames[joint_name] = child_joint_frame
            joint_positions[joint_name] = parent_joint_frame[:3, 3].copy()
            link_transforms[joint.child_link_name] = child_link_transform
            queue.append(joint.child_link_name)

    link_positions = {
        link_name: transform[:3, 3].copy()
        for link_name, transform in link_transforms.items()
    }
    fingertip_transforms = {
        link_name: link_transforms[link_name]
        for link_name in model.leaf_link_names
    }
    fingertip_positions = {
        link_name: transform[:3, 3].copy()
        for link_name, transform in fingertip_transforms.items()
    }

    return HandFKResult(
        root_link_name=model.root_link_name,
        joint_values={joint_name: float(joint_values_by_name.get(joint_name, 0.0)) for joint_name in model.joint_names},
        link_transforms=link_transforms,
        joint_parent_frames=joint_parent_frames,
        joint_child_frames=joint_child_frames,
        joint_positions=joint_positions,
        link_positions=link_positions,
        fingertip_transforms=fingertip_transforms,
        fingertip_positions=fingertip_positions,
    )


__all__ = [
    "HandJointTF",
    "HandTFModel",
    "HandFKResult",
    "pose7_to_transform",
    "invert_transform",
    "axis_angle_to_transform",
    "build_hand_tf_model",
    "joint_state_dict_from_array",
    "compute_root_relative_fk",
]
