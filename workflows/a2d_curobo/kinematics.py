from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET

import numpy as np

from dexgrasplab.kinematics.hand_tf_ry2 import pose7_to_transform
from dexgrasplab.kinematics.robot_config import (
    ARM_URDF_PATH as PLACO_ARM_IK_URDF_PATH,
    DEFAULT_ARM1_JOINT_NAMES as ARM1_JOINT_NAMES,
    WAIST_JOINT_NAMES,
    HAND_ACTIVE_JOINT_NAMES,
    LEFT_HAND_ACTIVE_JOINT_NAMES,
)
from workflows.a2d_curobo.actions import ARM2_JOINT_NAMES
from workflows.a2d_curobo.geometry import (
    PLACO_HAND_ROOT_FRAME,
    _pose_from_transform,
)

if TYPE_CHECKING:
    from dexgrasplab.kinematics.hand_ik_placo import (
        PlacoHandIKSolver,
    )


HAND_ACTIVE_JOINT_LIMITS_RAD = (
    (0.0, 2.3559998),
    (0.0, 1.518),
    (0.0, 1.5709999),
    (0.0, 1.5709999),
    (0.0, 1.5449999),
    (0.0, 0.698),
)
_A2D_ARM1_JOINT_LIMITS_FALLBACK_RAD = (
    (-2.879999927, 2.879999927),
    (-1.744999952, 1.739999867),
    (-2.879999927, 2.879999927),
    (-1.569999908, 1.219999954),
    (-2.879999927, 2.879999927),
    (-1.479999977, 1.479999977),
    (-2.879999927, 2.879999927),
)
_A2D_ARM2_JOINT_LIMITS_FALLBACK_RAD = (
    (-2.879999927, 2.879999927),
    (-1.799999821, 1.744999952),
    (-2.879999927, 2.879999927),
    (-1.219999954, 1.569999908),
    (-2.879999927, 2.879999927),
    (-1.479999977, 1.479999977),
    (-2.879999927, 2.879999927),
)


def _load_joint_limits_from_urdf(
    urdf_path: Path,
    joint_names: tuple[str, ...],
    fallback_limits: tuple[tuple[float, float], ...],
) -> tuple[tuple[float, float], ...]:
    try:
        root = ET.parse(urdf_path).getroot()
    except Exception:
        return tuple(
            (float(lower), float(upper))
            for lower, upper in fallback_limits
        )

    parsed_limits: dict[str, tuple[float, float]] = {}
    for joint_elem in root.findall("joint"):
        joint_name = joint_elem.get("name")
        limit_elem = joint_elem.find("limit")
        if joint_name is None or limit_elem is None:
            continue
        lower_text = limit_elem.get("lower")
        upper_text = limit_elem.get("upper")
        if lower_text is None or upper_text is None:
            continue
        try:
            parsed_limits[str(joint_name)] = (
                float(lower_text),
                float(upper_text),
            )
        except ValueError:
            continue

    return tuple(
        parsed_limits.get(
            joint_name,
            (float(fallback[0]), float(fallback[1])),
        )
        for joint_name, fallback in zip(joint_names, fallback_limits)
    )


A2D_USD_ARM1_JOINT_LIMITS_RAD = _load_joint_limits_from_urdf(
    PLACO_ARM_IK_URDF_PATH,
    ARM1_JOINT_NAMES,
    _A2D_ARM1_JOINT_LIMITS_FALLBACK_RAD,
)
A2D_USD_ARM2_JOINT_LIMITS_RAD = _load_joint_limits_from_urdf(
    PLACO_ARM_IK_URDF_PATH,
    ARM2_JOINT_NAMES,
    _A2D_ARM2_JOINT_LIMITS_FALLBACK_RAD,
)

JOINT_VALUE_LIMITS_RAD: dict[str, tuple[float, float]] = {
    "joint_waist_link": (0.0, 0.5),
    "joint_body_link": (0.0, 1.0471976),
}
for _joint_name, _joint_limits in zip(
    ARM1_JOINT_NAMES,
    A2D_USD_ARM1_JOINT_LIMITS_RAD,
):
    JOINT_VALUE_LIMITS_RAD[_joint_name] = _joint_limits
for _joint_name, _joint_limits in zip(
    ARM2_JOINT_NAMES,
    A2D_USD_ARM2_JOINT_LIMITS_RAD,
):
    JOINT_VALUE_LIMITS_RAD[_joint_name] = _joint_limits
for _joint_names in (HAND_ACTIVE_JOINT_NAMES, LEFT_HAND_ACTIVE_JOINT_NAMES):
    for _joint_name, _joint_limits in zip(
        _joint_names,
        HAND_ACTIVE_JOINT_LIMITS_RAD,
    ):
        JOINT_VALUE_LIMITS_RAD[_joint_name] = _joint_limits


def sync_joint_value_limits_from_observation(
    observation: dict[str, np.ndarray],
) -> bool:
    lower = np.asarray(
        observation.get("arm_joint_limits_lower", []),
        dtype=np.float64,
    ).reshape(-1)
    upper = np.asarray(
        observation.get("arm_joint_limits_upper", []),
        dtype=np.float64,
    ).reshape(-1)
    arm_joint_names = (*ARM1_JOINT_NAMES, *ARM2_JOINT_NAMES)
    if lower.size < len(arm_joint_names) or upper.size < len(arm_joint_names):
        return False

    changed_joint_names = []
    for joint_index, joint_name in enumerate(arm_joint_names):
        lower_value = float(lower[joint_index])
        upper_value = float(upper[joint_index])
        if (
            not np.isfinite(lower_value)
            or not np.isfinite(upper_value)
            or lower_value >= upper_value
        ):
            continue
        previous_limits = JOINT_VALUE_LIMITS_RAD.get(joint_name)
        updated_limits = (lower_value, upper_value)
        if previous_limits is None or max(
            abs(float(previous_limits[0]) - lower_value),
            abs(float(previous_limits[1]) - upper_value),
        ) > 1e-6:
            JOINT_VALUE_LIMITS_RAD[joint_name] = updated_limits
            changed_joint_names.append(joint_name)

    if changed_joint_names:
        print(
            "[a2d-kinematics] synced joint limits from Isaac observation:",
            ", ".join(changed_joint_names[:6]),
            "..." if len(changed_joint_names) > 6 else "",
        )
        return True
    return False


def _wrap_angle_rad(value: float) -> float:
    return float((float(value) + np.pi) % (2.0 * np.pi) - np.pi)


def _normalize_seed_joint_value(joint_name: str, joint_value: float) -> float:
    if joint_name == "joint_waist_link":
        lower, upper = JOINT_VALUE_LIMITS_RAD[joint_name]
        return float(np.clip(float(joint_value), float(lower), float(upper)))
    normalized = _wrap_angle_rad(joint_value)
    joint_limits = JOINT_VALUE_LIMITS_RAD.get(joint_name)
    if joint_limits is None:
        return normalized
    lower, upper = joint_limits
    return float(np.clip(normalized, float(lower), float(upper)))


def _arm2_values_from_arm_state(arms: np.ndarray) -> np.ndarray:
    values = np.asarray(arms, dtype=np.float32).reshape(-1)
    if values.size >= len(ARM1_JOINT_NAMES) + len(ARM2_JOINT_NAMES):
        start = len(ARM1_JOINT_NAMES)
        return values[start : start + len(ARM2_JOINT_NAMES)].copy()
    return np.asarray([], dtype=np.float32)


def seed_joint_values_from_observation(
    observation: dict[str, np.ndarray],
) -> dict[str, float]:
    joint_values_by_name: dict[str, float] = {}

    waist = np.asarray(
        observation.get("waist_joints_states", []),
        dtype=np.float32,
    ).reshape(-1)
    for joint_name, joint_value in zip(
        WAIST_JOINT_NAMES,
        waist[: len(WAIST_JOINT_NAMES)],
    ):
        joint_values_by_name[joint_name] = _normalize_seed_joint_value(
            joint_name,
            float(joint_value),
        )

    arms = np.asarray(
        observation.get("arm_joints_states", []),
        dtype=np.float32,
    ).reshape(-1)
    if arms.size >= 14:
        for joint_name, joint_value in zip(ARM1_JOINT_NAMES, arms[:7]):
            joint_values_by_name[joint_name] = _normalize_seed_joint_value(
                joint_name,
                float(joint_value),
            )
        for joint_name, joint_value in zip(
            ARM2_JOINT_NAMES,
            _arm2_values_from_arm_state(arms),
        ):
            joint_values_by_name[joint_name] = _normalize_seed_joint_value(
                joint_name,
                float(joint_value),
            )

    hand_left = np.asarray(
        observation.get("hand_left_joints_states", []),
        dtype=np.float32,
    ).reshape(-1)
    for joint_name, joint_value in zip(
        LEFT_HAND_ACTIVE_JOINT_NAMES,
        hand_left[: len(LEFT_HAND_ACTIVE_JOINT_NAMES)],
    ):
        joint_values_by_name[joint_name] = _normalize_seed_joint_value(
            joint_name,
            float(joint_value),
        )

    hand_right = np.asarray(
        observation.get("hand_right_joints_states", []),
        dtype=np.float32,
    ).reshape(-1)
    for joint_name, joint_value in zip(
        HAND_ACTIVE_JOINT_NAMES,
        hand_right[: len(HAND_ACTIVE_JOINT_NAMES)],
    ):
        joint_values_by_name[joint_name] = _normalize_seed_joint_value(
            joint_name,
            float(joint_value),
        )
    return joint_values_by_name


def build_pregrasp_pose(
    grasp_pose_world: np.ndarray,
    approach_axis_world: np.ndarray,
    backoff_m: float,
) -> np.ndarray:
    axis = np.asarray(approach_axis_world, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize a near-zero vector.")
    axis = axis / norm
    pregrasp_pose_world = np.asarray(
        grasp_pose_world,
        dtype=np.float32,
    ).reshape(7).copy()
    pregrasp_pose_world[:3] -= float(backoff_m) * axis.astype(np.float32)
    return pregrasp_pose_world


def convert_model_root_pose_to_placo_hand_root_pose(
    solver: PlacoHandIKSolver,
    pose_result: Any,
    model_root_pose_world: np.ndarray,
    active_hand_qpos: np.ndarray | None = None,
    *,
    hand_root_frame: str = PLACO_HAND_ROOT_FRAME,
) -> np.ndarray:
    model_root_pose_world = np.asarray(
        model_root_pose_world,
        dtype=np.float32,
    ).reshape(7)
    if str(solver.hand_kinematics.model.root_link_name) == hand_root_frame:
        return model_root_pose_world.copy()

    if active_hand_qpos is None:
        fk = solver.hand_kinematics.forward_kinematics(
            pose_result.full_joint_values
        )
    else:
        fk = solver.hand_kinematics.forward_kinematics_from_active_array(
            np.asarray(active_hand_qpos, dtype=np.float64).reshape(-1),
            solver.hand_kinematics.active_joint_names,
        )
    if hand_root_frame not in fk.link_transforms:
        raise KeyError(
            f"Hand FK root is {solver.hand_kinematics.model.root_link_name!r}, but "
            f"{hand_root_frame!r} is not present in the hand kinematic tree."
        )

    world_to_model_root = pose7_to_transform(model_root_pose_world)
    return _pose_from_transform(
        world_to_model_root @ fk.link_transforms[hand_root_frame]
    )
