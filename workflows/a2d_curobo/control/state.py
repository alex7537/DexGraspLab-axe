"""Collection state control; one prepare/finish cycle per physics tick."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from workflows.a2d_curobo.config import HandExecutionSettings


EXECUTE_THUMB_RAMP = "thumb"


EXECUTE_THUMB_HOLD = "thumb-hold"


EXECUTE_PREGRASP = "pregrasp"


EXECUTE_GRASP_SERVO = "grasp-servo"


EXECUTE_GRASP_PROGRESS = "grasp-progress-servo"


EXECUTE_GRASP_SETTLE = "grasp-final-servo-settle"


EXECUTE_DONE = "execute-done"


EXECUTE_FAILED = "execute-failed"


CLOSE_MIDDLE = "close-middle"


CLOSE_MIDDLE_SETTLE = "close-middle-settle"


CLOSE_THUMB = "close-thumb"


CLOSE_THUMB_SETTLE = "close-thumb-settle"


CLOSE_SIDE = "close-side"


CLOSE_FINAL_SETTLE = "close-final-settle"


CLOSE_FOUR_FINGER_LOCK = "close-four-finger-lock"


CLOSE_SQUEEZE = "close-squeeze"


CLOSE_LIFT_HOLD_SETTLE = "close-lift-hold-settle"


CLOSE_DONE = "close-done"


CLOSE_FAILED = "close-failed"


LIFT_SERVO = "lift-servo"


LIFT_DONE = "lift-done"


def _wrist_pose(observation: dict[str, np.ndarray]) -> np.ndarray:
    return (
        np.asarray(
            observation["wrist_pose_world"],
            dtype=np.float32,
        )
        .reshape(-1)[:7]
        .copy()
    )


@dataclass(frozen=True)
class TickCommand:
    env_id: int
    action: np.ndarray | None = None
    wrist_pose_world: np.ndarray | None = None
    hand_qpos6: np.ndarray | None = None
    observe_after_tick: bool = False
    record_after_tick: bool = False
    label: str = ""
    arm2_target: np.ndarray | None = None
    hand_target: np.ndarray | None = None


@dataclass
class PoseServoControl:
    start_pose_world: np.ndarray
    current_pose_world: np.ndarray
    target_pose_world: np.ndarray
    hold_hand_qpos6: np.ndarray
    waypoint_count: int
    waypoint_index: int = 0
    request_index: int = 0
    physics_left: int = 0
    waypoint: np.ndarray | None = None
    before_observation: dict[str, np.ndarray] | None = None


@dataclass
class ExecuteControl:
    phase: str
    action_trace_stride: int
    pose_request_ticks: int
    thumb_start: np.ndarray
    thumb_target: np.ndarray
    thumb_index: int
    step_index: int = 0
    repeat_index: int = 0
    current_action: np.ndarray | None = None
    current_arm2_target: np.ndarray | None = None
    last_error: float = 0.0
    stall_count: int = 0
    pregrasp_targets: np.ndarray | None = None
    pregrasp_hand_target: np.ndarray | None = None
    pregrasp_base_action: np.ndarray | None = None
    pose: PoseServoControl | None = None
    actual_pregrasp_pose_world: np.ndarray | None = None
    approach_axis_world: np.ndarray | None = None
    failure_reason: str | None = None

    @property
    def done(self) -> bool:
        return self.phase == EXECUTE_DONE

    @property
    def failed(self) -> bool:
        return self.phase == EXECUTE_FAILED


@dataclass
class CloseControl:
    phase: str
    action_trace_stride: int
    target: np.ndarray
    actual: np.ndarray
    command: np.ndarray
    hold_arm2: np.ndarray
    settings: HandExecutionSettings
    specs: list[tuple[int, str, float]]
    active_joint_indices: set[int]
    round_index: int = 0
    step_index: int = 0
    repeat_index: int = 0
    current_action: np.ndarray | None = None
    last_actual: np.ndarray | None = None
    last_error: float = 0.0
    stall_count: int = 0
    squeeze_start: np.ndarray | None = None
    squeeze_target: np.ndarray | None = None
    failure_reason: str | None = None

    @property
    def done(self) -> bool:
        return self.phase == CLOSE_DONE

    @property
    def failed(self) -> bool:
        return self.phase == CLOSE_FAILED


@dataclass
class LiftControl:
    phase: str
    pose_request_ticks: int
    pose: PoseServoControl | None
    failure_reason: str | None = None

    @property
    def done(self) -> bool:
        return self.phase == LIFT_DONE


def _record_due(step_index: int, total_steps: int, stride: int) -> bool:
    return (step_index + 1) % stride == 0 or step_index + 1 == total_steps
