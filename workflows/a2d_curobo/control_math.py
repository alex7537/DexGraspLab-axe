from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import workflows.a2d_curobo.config as a2d_config
from workflows.a2d_curobo.actions import (
    ARM2_JOINT_NAMES,
    extract_arm2_qpos7,
    extract_hand_qpos6,
)
from workflows.a2d_curobo.geometry import (
    _normalize_vector,
    _offset_pose_along_axis,
    _pose_error,
)
from workflows.a2d_curobo.types import PregraspCandidate


EXECUTE_REPEAT_STEPS = 2
EXECUTE_SIM_DT_S = 1.0 / 120.0
EXECUTE_MAX_JOINT_STEP_RAD = 0.025
PLAN_GRASP_MIN_PROXY_BOTTOM_CLEARANCE_M = 0.006
GRASP_COMMITTED_CARTESIAN_STEP_M = 0.006
GRASP_SERVO_MAX_JOINT_DELTA_RAD = 0.35
GRASP_DIRECTIONAL_APPROACH_MIN_M = 0.04
GRASP_DIRECTIONAL_APPROACH_MAX_M = 0.10
GRASP_SERVO_POS_TOL_M = 0.010
GRASP_SERVO_MAX_STEPS_PER_WAYPOINT = 12
GRASP_FINAL_SETTLE_STEPS = 5
GRASP_APPROACH_PROGRESS_TOL_M = 0.006
GRASP_APPROACH_PROGRESS_EXTRA_STEPS = 10
GRASP_CLOSE_PROGRESS_SLACK_M = 0.012
GRASP_CLOSE_POS_TOL_M = 0.020
GRASP_CLOSE_LATERAL_TOL_M = 0.020
LIFT_COMMITTED_PROGRESS_EPS_M = 0.001
LIFT_SERVO_Z_TOL_M = 0.004
LIFT_SERVO_MAX_STEPS_PER_WAYPOINT = 12
LIFT_HOLD_SETTLE_STEPS = 9
SUCCESS_LIFT_HEIGHT_M = 0.025


@dataclass(frozen=True)
class StagePosePolicy:
    label: str
    pos_tol_m: float
    rot_tol_rad: float
    require_orientation: bool


PREGRASP_POSE_POLICY = StagePosePolicy(
    label="pregrasp",
    pos_tol_m=float(a2d_config.EXECUTE_WRIST_POS_TOL_M),
    rot_tol_rad=float(a2d_config.EXECUTE_WRIST_ROT_TOL_RAD),
    require_orientation=bool(a2d_config.PREGRASP_SOLVE_ORIENTATION),
)
GRASP_POSE_POLICY = StagePosePolicy(
    label="grasp",
    pos_tol_m=float(a2d_config.EXECUTE_WRIST_POS_TOL_M),
    rot_tol_rad=float(a2d_config.EXECUTE_WRIST_ROT_TOL_RAD),
    require_orientation=bool(a2d_config.GRASP_EXECUTE_SOLVE_ORIENTATION),
)


def _densify_trajectory(trajectory: np.ndarray) -> np.ndarray:
    qpos = np.asarray(trajectory, dtype=np.float32).reshape(-1, len(ARM2_JOINT_NAMES))
    if qpos.shape[0] < 2:
        return qpos
    dense_rows = [qpos[0]]
    for start, end in zip(qpos[:-1], qpos[1:]):
        segments = max(
            1,
            int(np.ceil(float(np.max(np.abs(end - start))) / float(EXECUTE_MAX_JOINT_STEP_RAD))),
        )
        for segment_index in range(1, segments + 1):
            alpha = float(segment_index) / float(segments)
            dense_rows.append(((1.0 - alpha) * start + alpha * end).astype(np.float32))
    return np.asarray(dense_rows, dtype=np.float32).reshape(-1, len(ARM2_JOINT_NAMES))


def _resample_trajectory(
    trajectory: np.ndarray,
    source_dt_s: float,
) -> np.ndarray:
    qpos = np.asarray(trajectory, dtype=np.float32).reshape(-1, len(ARM2_JOINT_NAMES))
    total_time_s = float(source_dt_s) * float(qpos.shape[0] - 1)
    source_times = np.arange(qpos.shape[0], dtype=np.float64) * float(source_dt_s)
    target_times = np.arange(0.0, total_time_s, EXECUTE_SIM_DT_S, dtype=np.float64)
    if target_times.size == 0 or target_times[-1] < total_time_s - 1e-9:
        target_times = np.append(target_times, total_time_s)
    else:
        target_times[-1] = total_time_s
    resampled = np.empty((target_times.size, qpos.shape[1]), dtype=np.float32)
    for joint_index in range(qpos.shape[1]):
        resampled[:, joint_index] = np.interp(
            target_times,
            source_times,
            qpos[:, joint_index],
        ).astype(np.float32)
    return resampled


def trajectory_for_execution(plan: Any) -> tuple[np.ndarray, int, str, float]:
    trajectory = np.asarray(plan.trajectory, dtype=np.float32).reshape(
        -1,
        len(ARM2_JOINT_NAMES),
    )
    plan_dt_s = float(getattr(plan, "interpolation_dt_s", 0.0))
    execution_mode = str(getattr(plan, "mode", ""))
    if trajectory.shape[0] < 2:
        return trajectory, 1, "single_point", plan_dt_s
    if np.isfinite(plan_dt_s) and plan_dt_s > EXECUTE_SIM_DT_S * (1.0 + 1e-6):
        return _resample_trajectory(trajectory, plan_dt_s), 1, "sim_dt_resampled", plan_dt_s
    repeat_steps = (
        max(1, int(round(plan_dt_s / EXECUTE_SIM_DT_S)))
        if np.isfinite(plan_dt_s) and plan_dt_s > 0.0
        else EXECUTE_REPEAT_STEPS
    )
    return _densify_trajectory(trajectory), repeat_steps, execution_mode or "hold_replay", plan_dt_s


def pose_policy_violation_text(
    policy: StagePosePolicy | None,
    position_error_m: float,
    rotation_error_rad: float,
) -> str | None:
    if policy is None:
        return None
    if not np.isfinite(position_error_m) or position_error_m > policy.pos_tol_m:
        return f"pos_err={position_error_m:.4f}m > {policy.pos_tol_m:.4f}m"
    if policy.require_orientation and (
        not np.isfinite(rotation_error_rad) or rotation_error_rad > policy.rot_tol_rad
    ):
        return (
            f"rot_err={np.rad2deg(rotation_error_rad):.1f}deg > "
            f"{np.rad2deg(policy.rot_tol_rad):.1f}deg"
        )
    return None


def print_execution_tracking(
    label: str,
    observation: dict[str, np.ndarray],
    plan: Any,
    hold_hand_qpos6: np.ndarray,
) -> None:
    actual_wrist = np.asarray(
        observation["wrist_pose_world"],
        dtype=np.float32,
    ).reshape(7)
    target_pose = np.asarray(
        getattr(plan, "final_pose_world", []),
        dtype=np.float32,
    ).reshape(-1)
    if target_pose.size >= 7:
        position_error, rotation_error = _pose_error(actual_wrist, target_pose[:7])
        print(
            f"[a2d-curobo-inprocess] {label} tracking "
            f"pos_err={position_error:.4f}m "
            f"rot_err={np.rad2deg(rotation_error):.1f}deg"
        )
    trajectory = np.asarray(plan.trajectory, dtype=np.float32).reshape(
        -1,
        len(ARM2_JOINT_NAMES),
    )
    arm_delta = trajectory[-1] - extract_arm2_qpos7(observation)
    hand_delta = np.asarray(hold_hand_qpos6, dtype=np.float32).reshape(6) - extract_hand_qpos6(
        observation
    )
    print("  final_arm2_target_minus_actual_max_abs:", float(np.max(np.abs(arm_delta))))
    print("  hold_hand_target_minus_actual_max_abs:", float(np.max(np.abs(hand_delta))))


def check_arm2_servo_joint_delta(
    label: str,
    before_observation: dict[str, np.ndarray],
    after_observation: dict[str, np.ndarray],
    max_joint_delta_rad: float,
) -> None:
    delta = extract_arm2_qpos7(after_observation) - extract_arm2_qpos7(before_observation)
    delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
    max_index = int(np.argmax(np.abs(delta)))
    max_delta = float(abs(delta[max_index]))
    if max_delta > float(max_joint_delta_rad):
        print(
            f"[a2d-curobo-inprocess] IK branch jump in {label}: "
            f"joint={ARM2_JOINT_NAMES[max_index]} delta={max_delta:.3f}rad"
        )


def runtime_grasp_target_pose_world(candidate: PregraspCandidate) -> np.ndarray:
    target = (
        np.asarray(
            candidate.execution_grasp_pose_world,
            dtype=np.float32,
        )
        .reshape(7)
        .copy()
    )
    if float(a2d_config.GRASP_EXECUTION_BACKOFF_M) > 0.0:
        target[:3] -= float(a2d_config.GRASP_EXECUTION_BACKOFF_M) * _normalize_vector(
            candidate.approach_axis_world
        ).astype(np.float32)
    return target


def directional_grasp_target_from_actual_pregrasp(
    candidate: PregraspCandidate,
    actual_pregrasp_pose_world: np.ndarray,
) -> np.ndarray:
    actual = np.asarray(actual_pregrasp_pose_world, dtype=np.float32).reshape(7)
    nominal_target = runtime_grasp_target_pose_world(candidate)
    approach_axis = _normalize_vector(candidate.approach_axis_world).astype(np.float32)
    approach_depth = float(np.dot(nominal_target[:3] - actual[:3], approach_axis))
    approach_depth = float(
        np.clip(
            approach_depth,
            GRASP_DIRECTIONAL_APPROACH_MIN_M,
            GRASP_DIRECTIONAL_APPROACH_MAX_M,
        )
    )
    target = actual.copy()
    target[:3] = actual[:3] + approach_depth * approach_axis
    return target


def execution_bite_pose_world(
    candidate: PregraspCandidate,
    settings: a2d_config.ExecutionSettings,
) -> np.ndarray | None:
    if settings.grasp_approach_extra_m <= 0.0:
        return None
    return _offset_pose_along_axis(
        candidate.execution_grasp_pose_world,
        candidate.approach_axis_world,
        settings.grasp_approach_extra_m,
    )
