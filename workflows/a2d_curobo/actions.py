from __future__ import annotations

import numpy as np

from dexgrasplab.kinematics.robot_config import (
    DEFAULT_ARM2_JOINT_NAMES as ARM2_JOINT_NAMES,
)


A2D_ARM2_ACTION_SLICE = slice(9, 16)
HAND_RIGHT_ACTION_SLICE = slice(22, 28)


def action_from_observation(observation: dict[str, np.ndarray]) -> np.ndarray:
    action = np.zeros(28, dtype=np.float32)
    for key, start, size in (
        ("waist_joints_states", 0, 2),
        ("arm_joints_states", 2, 14),
        ("hand_left_joints_states", 16, 6),
        ("hand_right_joints_states", 22, 6),
    ):
        values = np.asarray(observation[key], dtype=np.float32).reshape(-1)
        action[start : start + size] = values[:size]
    arm2_target = np.asarray(
        observation.get("arm2_joints_target", []),
        dtype=np.float32,
    ).reshape(-1)
    if arm2_target.size >= 7:
        action[A2D_ARM2_ACTION_SLICE] = arm2_target[:7]
    return action


def arm_hand_actions_from_observation(
    observation: dict[str, np.ndarray],
    actions13: np.ndarray,
) -> np.ndarray:
    targets = np.asarray(actions13, dtype=np.float32).reshape(-1, 13)
    actions = np.repeat(
        action_from_observation(observation).reshape(1, 28),
        targets.shape[0],
        axis=0,
    )
    actions[:, A2D_ARM2_ACTION_SLICE] = targets[:, :7]
    actions[:, HAND_RIGHT_ACTION_SLICE] = targets[:, 7:13]
    return actions.astype(np.float32, copy=False)


def repeated_arm_hand_action(
    observation: dict[str, np.ndarray],
    arm2_target: np.ndarray,
    hand_qpos6: np.ndarray,
    repeat_steps: int,
) -> np.ndarray:
    target = np.concatenate(
        (
            np.asarray(arm2_target, dtype=np.float32).reshape(7),
            np.asarray(hand_qpos6, dtype=np.float32).reshape(-1)[:6],
        )
    )
    return arm_hand_actions_from_observation(
        observation,
        np.repeat(target.reshape(1, 13), int(repeat_steps), axis=0),
    )


def extract_arm2_qpos7(observation: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(
        observation["arm_joints_states"],
        dtype=np.float32,
    ).reshape(-1)[-7:].copy()


def extract_hand_qpos6(observation: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(
        observation["hand_right_joints_states"],
        dtype=np.float32,
    ).reshape(-1)[:6].copy()
