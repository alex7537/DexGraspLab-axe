from __future__ import annotations

import numpy as np


HAND_CLOSE_UPPER_LIMITS_RAD = np.asarray(
    [2.3559998, 1.518, 1.5709999, 1.5709999, 1.5449999, 0.698],
    dtype=np.float32,
)
MIDDLE_CLOSE_LEAD_RAD = float(np.deg2rad(5.0))
SIDE_CLOSE_OVER_MIDDLE_RAD = float(np.deg2rad(2.0))
MAX_EXTRA_CLOSE_RAD = float(np.deg2rad(20.0))
GUARDED_CLOSE_CAP_RAD_BY_JOINT = {
    "hand2_joint_link_1_2": float(HAND_CLOSE_UPPER_LIMITS_RAD[5]),
    "hand2_joint_link_2_1": float(HAND_CLOSE_UPPER_LIMITS_RAD[1]),
    "hand2_joint_link_3_1": float(HAND_CLOSE_UPPER_LIMITS_RAD[2]),
    "hand2_joint_link_4_1": float(HAND_CLOSE_UPPER_LIMITS_RAD[3]),
    "hand2_joint_link_5_1": float(HAND_CLOSE_UPPER_LIMITS_RAD[4]),
}


def _thumb_preshape_hand_qpos6(
    current_hand_qpos6: np.ndarray,
    target_hand_qpos6: np.ndarray,
    thumb_joint_index: int,
) -> np.ndarray:
    current_hand = np.asarray(current_hand_qpos6, dtype=np.float32).reshape(-1)
    target_hand = np.asarray(target_hand_qpos6, dtype=np.float32).reshape(-1)
    if current_hand.size < 6 or target_hand.size < 6:
        raise RuntimeError("Need 6 right-hand joints to build thumb pre-shape qpos.")
    hold_hand = current_hand[:6].copy()
    hold_hand[int(thumb_joint_index)] = float(target_hand[int(thumb_joint_index)])
    return hold_hand


def _build_tight_close_hand_qpos6(
    current_hand_qpos6: np.ndarray,
    planned_hand_qpos6: np.ndarray,
    finger_close_extra_rad: float,
    thumb_flex_close_extra_rad: float,
) -> np.ndarray:
    current_hand = np.asarray(current_hand_qpos6, dtype=np.float32).reshape(-1)
    planned_hand = np.asarray(planned_hand_qpos6, dtype=np.float32).reshape(-1)
    if current_hand.size < 6 or planned_hand.size < 6:
        raise RuntimeError("Need 6 right-hand joints to build tight close qpos.")

    target_hand = planned_hand[:6].copy()
    finger_extra = min(MAX_EXTRA_CLOSE_RAD, max(0.0, float(finger_close_extra_rad)))
    middle_target = min(
        float(HAND_CLOSE_UPPER_LIMITS_RAD[2]) - 0.14,
        max(float(planned_hand[2]), float(current_hand[2]), 0.0)
        + MIDDLE_CLOSE_LEAD_RAD
        + finger_extra,
    )
    target_hand[2] = middle_target
    for joint_index in (1, 3, 4):
        target_hand[joint_index] = min(
            float(HAND_CLOSE_UPPER_LIMITS_RAD[joint_index]) - 0.06,
            max(float(current_hand[joint_index]), middle_target + SIDE_CLOSE_OVER_MIDDLE_RAD),
        )
    thumb_extra = min(MAX_EXTRA_CLOSE_RAD, max(0.0, float(thumb_flex_close_extra_rad)))
    target_hand[5] = min(
        float(HAND_CLOSE_UPPER_LIMITS_RAD[5]),
        max(float(target_hand[5]), float(current_hand[5]), 0.0) + thumb_extra,
    )
    return np.clip(target_hand, 0.0, HAND_CLOSE_UPPER_LIMITS_RAD)


def _build_squeeze_hand_qpos6(
    current_hand_qpos6: np.ndarray,
    previous_target_hand_qpos6: np.ndarray,
    finger_squeeze_step_rad: float,
    thumb_flex_squeeze_step_rad: float,
) -> np.ndarray:
    current_hand = np.asarray(current_hand_qpos6, dtype=np.float32).reshape(-1)
    previous_target = np.asarray(previous_target_hand_qpos6, dtype=np.float32).reshape(-1)
    if current_hand.size < 6 or previous_target.size < 6:
        raise RuntimeError("Need 6 right-hand joints to build squeeze qpos.")

    target_hand = previous_target[:6].copy()
    finger_step = max(0.0, float(finger_squeeze_step_rad))
    thumb_step = max(0.0, float(thumb_flex_squeeze_step_rad))

    for joint_index in (1, 2, 3, 4):
        target_hand[joint_index] = (
            max(
                float(target_hand[joint_index]),
                float(current_hand[joint_index]),
                0.0,
            )
            + finger_step
        )
    target_hand[5] = max(float(target_hand[5]), float(current_hand[5]), 0.0) + thumb_step
    return np.clip(target_hand, 0.0, HAND_CLOSE_UPPER_LIMITS_RAD)


def planned_close_target_for_joint(
    joint_order: list[str],
    planned_hand_qpos6: np.ndarray,
    actual_hand_qpos6: np.ndarray,
    joint_name: str,
    extra_rad: float,
) -> tuple[int, float] | None:
    if joint_name not in joint_order:
        return None
    joint_index = joint_order.index(joint_name)
    planned = np.asarray(planned_hand_qpos6, dtype=np.float32).reshape(6)
    actual = np.asarray(actual_hand_qpos6, dtype=np.float32).reshape(6)
    cap = float(
        GUARDED_CLOSE_CAP_RAD_BY_JOINT.get(
            joint_name,
            HAND_CLOSE_UPPER_LIMITS_RAD[joint_index],
        )
    )
    target = max(
        float(planned[joint_index]) + max(0.0, float(extra_rad)),
        float(actual[joint_index]),
    )
    return joint_index, min(cap, target)
