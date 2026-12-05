from __future__ import annotations

from typing import Any

import numpy as np

from dexgrasplab.kinematics.robot_config import (
    A2D_HAND_PREFIX,
    HAND_SOLVER_PREFIX,
    HAND_DATA_CONFIG,
)


OBJECT_NAME_CANDIDATES = ("target", "object1")

def _solver_joint_name(
    joint_name: str, joint_prefix: str = A2D_HAND_PREFIX, solver_prefix: str = HAND_SOLVER_PREFIX,
) -> str:
    if joint_name.startswith(joint_prefix):
        return solver_prefix + joint_name[len(joint_prefix) :]
    return joint_name


def _quat_wxyz_from_rpy(rpy_xyz: tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = (float(value) for value in rpy_xyz)
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return np.asarray(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float32,
    )


def _pose7_from_xyz_rpy(
    xyz: tuple[float, float, float],
    rpy_xyz: tuple[float, float, float],
) -> np.ndarray:
    return np.asarray(
        [float(xyz[0]), float(xyz[1]), float(xyz[2]), *_quat_wxyz_from_rpy(rpy_xyz)],
        dtype=np.float32,
    )


def normalize_hand_gt_data(gt_data: dict[str, Any]) -> dict[str, Any]:
    config = HAND_DATA_CONFIG
    joint_prefix, solver_prefix = config["joint_prefix"], config["solver_prefix"]
    selected_joint_names = [
        str(name)
        for name in gt_data.get("hand_joint_names", [])
        if str(name).startswith(joint_prefix)
        and str(name) != config["virtual_joint"]
    ]
    if not selected_joint_names:
        return gt_data

    selected_set = set(selected_joint_names)
    normalized = dict(gt_data)
    parent_links = dict(gt_data.get("hand_joint_parent_links", {}))
    child_links = dict(gt_data.get("hand_joint_child_links", {}))
    axes = dict(gt_data.get("hand_joint_axes", {}))
    parent_poses = dict(gt_data.get("hand_joint_local_poses_parent", {}))
    child_poses = dict(gt_data.get("hand_joint_local_poses_child", {}))

    normalized_parent_links = {}
    normalized_child_links = {}
    normalized_axes = {}
    normalized_parent_poses = {}
    normalized_child_poses = {}
    link_names: set[str] = set()

    for joint_name in selected_joint_names:
        solver_name = _solver_joint_name(joint_name, joint_prefix, solver_prefix)
        parent_link = str(parent_links[joint_name])
        child_link = str(child_links[joint_name])
        normalized_parent_links[solver_name] = parent_link
        normalized_child_links[solver_name] = child_link
        normalized_axes[solver_name] = axes[joint_name]
        normalized_parent_poses[solver_name] = parent_poses[joint_name]
        normalized_child_poses[solver_name] = child_poses[joint_name]
        link_names.update((parent_link, child_link))

    for joint_name, parent_link, child_link, xyz, rpy in config["tip_joints"]:
        if parent_link not in link_names:
            continue
        normalized_parent_links[joint_name] = parent_link
        normalized_child_links[joint_name] = child_link
        normalized_axes[joint_name] = np.zeros(3, dtype=np.float32)
        normalized_parent_poses[joint_name] = _pose7_from_xyz_rpy(xyz, rpy)
        normalized_child_poses[joint_name] = np.asarray(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )
        selected_joint_names.append(joint_name)
        link_names.add(child_link)

    root_candidates = set(normalized_parent_links.values()) - set(
        normalized_child_links.values()
    )
    if config["root_candidates"][0] in link_names:
        root_link_name = config["root_candidates"][0]
    elif config["root_candidates"][1] in link_names:
        root_link_name = config["root_candidates"][1]
    elif root_candidates:
        root_link_name = sorted(root_candidates)[0]
    else:
        root_link_name = config["root_frame"]

    normalized["hand_root_link_name"] = root_link_name
    normalized["hand_joint_names"] = [
        _solver_joint_name(name, joint_prefix, solver_prefix) for name in selected_joint_names
    ]
    normalized["hand_active_joint_names"] = [
        _solver_joint_name(name, joint_prefix, solver_prefix)
        for name in gt_data.get("hand_active_joint_names", [])
        if name in selected_set
    ]
    normalized["hand_link_names"] = sorted(link_names)
    normalized["hand_joint_parent_links"] = normalized_parent_links
    normalized["hand_joint_child_links"] = normalized_child_links
    normalized["hand_joint_axes"] = normalized_axes
    normalized["hand_joint_local_poses_parent"] = normalized_parent_poses
    normalized["hand_joint_local_poses_child"] = normalized_child_poses

    mimic_fields = (
        "hand_joint_mimic_reference_joints",
        "hand_joint_mimic_reference_axes",
        "hand_joint_mimic_target_axes",
        "hand_joint_mimic_gearing",
        "hand_joint_mimic_offsets",
    )
    for field in mimic_fields:
        normalized[field] = {}

    reference_joints = gt_data.get("hand_joint_mimic_reference_joints", {})
    for joint_name, reference_joint in reference_joints.items():
        if joint_name not in selected_set or reference_joint not in selected_set:
            continue
        solver_name = _solver_joint_name(joint_name, joint_prefix, solver_prefix)
        normalized["hand_joint_mimic_reference_joints"][solver_name] = (
            _solver_joint_name(reference_joint, joint_prefix, solver_prefix)
        )
        for field in mimic_fields[1:]:
            values = gt_data.get(field, {})
            if joint_name in values:
                normalized[field][solver_name] = values[joint_name]

    return normalized


def select_object_name(gt_data: dict[str, Any], requested_name: str | None) -> str:
    vertices = gt_data.get("vertices", {})
    poses = gt_data.get("poses", {})
    faces = gt_data.get("faces", {})
    if requested_name:
        if requested_name in vertices and requested_name in poses and requested_name in faces:
            return requested_name
        raise RuntimeError(f"Requested object {requested_name!r} is not present in gt_data")
    for object_name in OBJECT_NAME_CANDIDATES:
        if object_name in vertices and object_name in poses and object_name in faces:
            return object_name
    raise RuntimeError(f"No usable target object in gt_data; vertices keys={list(vertices.keys())}")
