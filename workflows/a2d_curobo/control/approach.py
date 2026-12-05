"""Collection approach control; one prepare/finish cycle per physics tick."""

from __future__ import annotations

import time
import numpy as np
from workflows.a2d_curobo.actions import A2D_ARM2_ACTION_SLICE
from workflows.a2d_curobo.actions import HAND_RIGHT_ACTION_SLICE
from workflows.a2d_curobo.actions import action_from_observation
from workflows.a2d_curobo.actions import extract_arm2_qpos7
from workflows.a2d_curobo.actions import extract_hand_qpos6
from workflows.a2d_curobo.actions import repeated_arm_hand_action
from workflows.a2d_curobo.control_math import GRASP_APPROACH_PROGRESS_EXTRA_STEPS
from workflows.a2d_curobo.control_math import GRASP_APPROACH_PROGRESS_TOL_M
from workflows.a2d_curobo.control_math import GRASP_CLOSE_LATERAL_TOL_M
from workflows.a2d_curobo.control_math import GRASP_CLOSE_POS_TOL_M
from workflows.a2d_curobo.control_math import GRASP_CLOSE_PROGRESS_SLACK_M
from workflows.a2d_curobo.control_math import GRASP_COMMITTED_CARTESIAN_STEP_M
from workflows.a2d_curobo.control_math import GRASP_FINAL_SETTLE_STEPS
from workflows.a2d_curobo.control_math import GRASP_POSE_POLICY
from workflows.a2d_curobo.control_math import GRASP_SERVO_MAX_JOINT_DELTA_RAD
from workflows.a2d_curobo.control_math import GRASP_SERVO_MAX_STEPS_PER_WAYPOINT
from workflows.a2d_curobo.control_math import GRASP_SERVO_POS_TOL_M
from workflows.a2d_curobo.control_math import check_arm2_servo_joint_delta
from workflows.a2d_curobo.control_math import directional_grasp_target_from_actual_pregrasp
from workflows.a2d_curobo.geometry import interpolate_pose7
from workflows.a2d_curobo.control_math import pose_policy_violation_text
from workflows.a2d_curobo.control_math import print_execution_tracking
from workflows.a2d_curobo.control_math import trajectory_for_execution
from workflows.a2d_curobo.geometry import _normalize_vector
from workflows.a2d_curobo.geometry import _pose_error
from workflows.a2d_curobo.planning import pregrasp_plan_reject_reason
from workflows.a2d_curobo.recording import EpisodeRecorder
from workflows.a2d_curobo.types import ActiveEpisodeState
from workflows.a2d_curobo.types import CollectorEnvState
from .state import (
    EXECUTE_DONE,
    EXECUTE_FAILED,
    EXECUTE_GRASP_PROGRESS,
    EXECUTE_GRASP_SERVO,
    EXECUTE_GRASP_SETTLE,
    EXECUTE_PREGRASP,
    EXECUTE_THUMB_HOLD,
    EXECUTE_THUMB_RAMP,
    ExecuteControl,
    PoseServoControl,
    TickCommand,
    _record_due,
    _wrist_pose,
)


def _grasp_metrics(
    observation: dict[str, np.ndarray],
    actual_pregrasp_pose_world: np.ndarray,
    grasp_target: np.ndarray,
    approach_axis_world: np.ndarray,
) -> tuple[float, float, float, float, float]:
    wrist_pose_world = _wrist_pose(observation)
    position_error, rotation_error = _pose_error(wrist_pose_world, grasp_target)
    target_progress = float(
        np.dot(
            grasp_target[:3] - actual_pregrasp_pose_world[:3],
            approach_axis_world,
        )
    )
    actual_progress = float(
        np.dot(
            wrist_pose_world[:3] - actual_pregrasp_pose_world[:3],
            approach_axis_world,
        )
    )
    target_delta = wrist_pose_world[:3] - grasp_target[:3]
    lateral_error = float(
        np.linalg.norm(
            target_delta - np.dot(target_delta, approach_axis_world) * approach_axis_world
        )
    )
    return (
        position_error,
        rotation_error,
        actual_progress,
        target_progress,
        lateral_error,
    )


def _grasp_close_ready(
    metrics: tuple[float, float, float, float, float],
) -> bool:
    position_error, _rotation_error, actual_progress, target_progress, lateral_error = metrics
    return bool(
        (
            actual_progress >= target_progress - float(GRASP_CLOSE_PROGRESS_SLACK_M)
            and lateral_error <= float(GRASP_CLOSE_LATERAL_TOL_M)
        )
        or position_error <= float(GRASP_CLOSE_POS_TOL_M)
    )


def _fail(control: ExecuteControl, reason: str) -> None:
    control.phase = EXECUTE_FAILED
    control.failure_reason = reason


def _enter_pregrasp(state: CollectorEnvState, control: ExecuteControl) -> None:
    episode = state.active_episode
    candidate = state.selected.candidate
    trajectory, repeat_steps, _mode, _plan_dt_s = trajectory_for_execution(
        state.selected.pregrasp_plan
    )
    control.pregrasp_targets = (
        np.repeat(trajectory, repeat_steps, axis=0) if repeat_steps > 1 else trajectory
    ).astype(np.float32, copy=False)
    control.pregrasp_hand_target = candidate.pregrasp_hold_hand_qpos6[:6].copy()
    control.pregrasp_base_action = action_from_observation(episode.observation)
    control.phase = EXECUTE_PREGRASP
    control.step_index = 0
    control.repeat_index = 0
    control.current_action = None


def _enter_grasp(state: CollectorEnvState, control: ExecuteControl) -> None:
    episode = state.active_episode
    actual_pregrasp = _wrist_pose(episode.observation)
    if actual_pregrasp.size < 7:
        _fail(control, "actual pregrasp wrist pose unavailable")
        return

    candidate = state.selected.candidate
    grasp_target = directional_grasp_target_from_actual_pregrasp(
        candidate,
        actual_pregrasp,
    )
    approach_axis = _normalize_vector(
        np.asarray(candidate.approach_axis_world, dtype=np.float64).reshape(3)
    ).astype(np.float32)
    path_length_m = float(np.linalg.norm(grasp_target[:3] - actual_pregrasp[:3]))
    control.pose = PoseServoControl(
        start_pose_world=actual_pregrasp.copy(),
        current_pose_world=actual_pregrasp.copy(),
        target_pose_world=grasp_target.copy(),
        hold_hand_qpos6=candidate.pregrasp_hold_hand_qpos6[:6].copy(),
        waypoint_count=max(
            1,
            int(np.ceil(path_length_m / max(1e-6, float(GRASP_COMMITTED_CARTESIAN_STEP_M)))),
        ),
    )
    control.actual_pregrasp_pose_world = actual_pregrasp.copy()
    control.approach_axis_world = approach_axis
    control.phase = EXECUTE_GRASP_SERVO
    control.step_index = 0
    episode.grasp_target = grasp_target.copy()


def _grasp_metrics_for_control(
    state: CollectorEnvState,
    control: ExecuteControl,
) -> tuple[float, float, float, float, float]:
    return _grasp_metrics(
        state.active_episode.observation,
        control.actual_pregrasp_pose_world,
        control.pose.target_pose_world,
        control.approach_axis_world,
    )


def _finish_grasp(state: CollectorEnvState, control: ExecuteControl) -> None:
    metrics = _grasp_metrics_for_control(state, control)
    if _grasp_close_ready(metrics):
        control.phase = EXECUTE_DONE
        return
    _fail(
        control,
        "grasp not close-ready: "
        f"progress={metrics[2]:.4f}m/{metrics[3]:.4f}m "
        f"pos_err={metrics[0]:.4f}m lateral_err={metrics[4]:.4f}m",
    )


def _enter_grasp_settle_or_finish(
    state: CollectorEnvState,
    control: ExecuteControl,
) -> None:
    metrics = _grasp_metrics_for_control(state, control)
    violation = pose_policy_violation_text(
        GRASP_POSE_POLICY,
        metrics[0],
        metrics[1],
    )
    if int(GRASP_FINAL_SETTLE_STEPS) > 0 and (
        violation is not None or not _grasp_close_ready(metrics)
    ):
        control.phase = EXECUTE_GRASP_SETTLE
        control.step_index = 0
        control.pose.request_index = 0
        control.pose.physics_left = 0
        control.pose.waypoint = None
        return
    _finish_grasp(state, control)


def _enter_progress_or_settle(
    state: CollectorEnvState,
    control: ExecuteControl,
) -> None:
    metrics = _grasp_metrics_for_control(state, control)
    if int(GRASP_APPROACH_PROGRESS_EXTRA_STEPS) > 0 and metrics[2] < metrics[3] - float(
        GRASP_APPROACH_PROGRESS_TOL_M
    ):
        control.phase = EXECUTE_GRASP_PROGRESS
        control.step_index = 0
        control.pose.request_index = 0
        control.pose.physics_left = 0
        control.pose.waypoint = None
        return
    _enter_grasp_settle_or_finish(state, control)


def start_execute(
    state: CollectorEnvState,
    *,
    action_trace_stride: int,
    pose_request_ticks: int,
) -> ExecuteControl:
    if state.scene is None or state.selected is None:
        raise RuntimeError(f"env {state.env_id} execute missing scene/selected candidate")
    plan = state.selected.pregrasp_plan
    reject_reason = pregrasp_plan_reject_reason(plan)
    if reject_reason is not None:
        raise RuntimeError(f"env {state.env_id} execute rejected pregrasp plan: {reject_reason}")
    if np.asarray(plan.trajectory).size == 0:
        raise RuntimeError(f"env {state.env_id} execute missing pregrasp trajectory")

    state.active_episode = ActiveEpisodeState(
        recorder=EpisodeRecorder(),
        object_pose_before_execute=state.scene.object_pose_world.copy(),
        observation=state.scene.observation,
        grasp_target=np.zeros(7, dtype=np.float32),
        execute_start_time=time.perf_counter(),
    )
    hand = extract_hand_qpos6(state.active_episode.observation)
    thumb_index = int(state.scene.thumb_joint_index)
    target = hand[:6].astype(np.float32, copy=True)
    if hand.size >= 6:
        target[thumb_index] = float(state.selected.candidate.planned_hand_qpos6[thumb_index])
    control = ExecuteControl(
        phase=EXECUTE_THUMB_RAMP,
        action_trace_stride=int(action_trace_stride),
        pose_request_ticks=int(pose_request_ticks),
        thumb_start=hand[:6].astype(np.float32, copy=True),
        thumb_target=target,
        thumb_index=thumb_index,
    )
    if hand.size < 6:
        _fail(control, "thumb preshape missing right-hand qpos")
    elif abs(float(target[thumb_index] - hand[thumb_index])) <= 1e-4:
        _enter_pregrasp(state, control)
    return control


def _prepare_thumb_action(
    state: CollectorEnvState,
    control: ExecuteControl,
    *,
    hand_target: np.ndarray,
    repeat_steps: int,
    label: str,
) -> TickCommand:
    episode = state.active_episode
    if control.current_action is None:
        control.current_arm2_target = extract_arm2_qpos7(episode.observation)[:7].copy()
        control.current_action = repeated_arm_hand_action(
            episode.observation,
            control.current_arm2_target,
            hand_target,
            1,
        )[0]
    record_after_tick = _record_due(
        control.repeat_index,
        repeat_steps,
        control.action_trace_stride,
    )
    return TickCommand(
        env_id=state.env_id,
        action=control.current_action,
        observe_after_tick=record_after_tick,
        record_after_tick=record_after_tick,
        label=label,
        arm2_target=control.current_arm2_target,
        hand_target=hand_target,
    )


def _prepare_pose_tick(
    state: CollectorEnvState,
    control: ExecuteControl,
    label: str,
) -> TickCommand:
    pose = control.pose
    request_start = pose.physics_left == 0
    if request_start:
        if label == EXECUTE_GRASP_SERVO and pose.waypoint is None:
            fraction = float(pose.waypoint_index + 1) / float(pose.waypoint_count)
            pose.waypoint = interpolate_pose7(
                pose.start_pose_world,
                pose.target_pose_world,
                fraction,
            )
        elif pose.waypoint is None:
            pose.waypoint = pose.target_pose_world.copy()
        pose.before_observation = state.active_episode.observation
        pose.physics_left = control.pose_request_ticks

    request_complete = pose.physics_left == 1
    return TickCommand(
        env_id=state.env_id,
        wrist_pose_world=pose.waypoint.copy() if request_start else None,
        hand_qpos6=pose.hold_hand_qpos6,
        observe_after_tick=request_complete,
        record_after_tick=request_complete,
        label=label,
        hand_target=pose.hold_hand_qpos6,
    )


def prepare_execute_tick(
    state: CollectorEnvState,
    control: ExecuteControl,
) -> TickCommand | None:
    if control.done or control.failed:
        return None

    if control.phase == EXECUTE_THUMB_RAMP:
        steps = int(state.settings.execution.thumb_preshape_steps)
        fraction = float(control.step_index + 1) / float(steps)
        hand_target = (
            (1.0 - fraction) * control.thumb_start + fraction * control.thumb_target
        ).astype(np.float32)
        return _prepare_thumb_action(
            state,
            control,
            hand_target=hand_target,
            repeat_steps=int(state.settings.execution.thumb_preshape_repeat_steps),
            label=EXECUTE_THUMB_RAMP,
        )

    if control.phase == EXECUTE_THUMB_HOLD:
        return _prepare_thumb_action(
            state,
            control,
            hand_target=control.thumb_target,
            repeat_steps=max(2, int(state.settings.execution.thumb_preshape_repeat_steps)),
            label=EXECUTE_THUMB_RAMP,
        )

    if control.phase == EXECUTE_PREGRASP:
        target = control.pregrasp_targets[control.step_index]
        action = control.pregrasp_base_action.copy()
        action[A2D_ARM2_ACTION_SLICE] = target
        action[HAND_RIGHT_ACTION_SLICE] = control.pregrasp_hand_target
        record_after_tick = _record_due(
            control.step_index,
            control.pregrasp_targets.shape[0],
            control.action_trace_stride,
        )
        return TickCommand(
            env_id=state.env_id,
            action=action,
            observe_after_tick=record_after_tick,
            record_after_tick=record_after_tick,
            label=EXECUTE_PREGRASP,
            arm2_target=target,
            hand_target=control.pregrasp_hand_target,
        )

    return _prepare_pose_tick(state, control, control.phase)


def _record_joint_tick(
    state: CollectorEnvState,
    command: TickCommand,
    observation: dict[str, np.ndarray],
) -> None:
    state.active_episode.observation = observation
    if command.record_after_tick:
        state.active_episode.recorder.observer(
            command.label,
            observation,
            command.arm2_target,
            command.hand_target,
        )


def _finish_thumb_ramp(
    state: CollectorEnvState,
    control: ExecuteControl,
) -> None:
    repeat_steps = int(state.settings.execution.thumb_preshape_repeat_steps)
    control.repeat_index += 1
    if control.repeat_index < repeat_steps:
        return
    control.repeat_index = 0
    control.current_action = None
    control.step_index += 1
    if control.step_index < int(state.settings.execution.thumb_preshape_steps):
        return

    actual = extract_hand_qpos6(state.active_episode.observation)
    error = abs(
        float(actual[control.thumb_index]) - float(control.thumb_target[control.thumb_index])
    )
    if error <= float(np.deg2rad(3.0)):
        _enter_pregrasp(state, control)
        return
    control.phase = EXECUTE_THUMB_HOLD
    control.step_index = 0
    control.last_error = error
    control.stall_count = 0


def _finish_thumb_hold(
    state: CollectorEnvState,
    control: ExecuteControl,
) -> None:
    repeat_steps = max(2, int(state.settings.execution.thumb_preshape_repeat_steps))
    control.repeat_index += 1
    if control.repeat_index < repeat_steps:
        return
    control.repeat_index = 0
    control.current_action = None
    actual = extract_hand_qpos6(state.active_episode.observation)
    error = abs(
        float(actual[control.thumb_index]) - float(control.thumb_target[control.thumb_index])
    )
    progress = control.last_error - error
    control.step_index += 1
    if error <= float(np.deg2rad(3.0)):
        _enter_pregrasp(state, control)
        return
    if progress < 5e-4:
        control.stall_count += 1
    else:
        control.stall_count = 0
    control.last_error = error
    if control.stall_count >= 20 or control.step_index >= 40:
        _enter_pregrasp(state, control)


def _finish_pose_request(
    state: CollectorEnvState,
    control: ExecuteControl,
    command: TickCommand,
    observation: dict[str, np.ndarray],
) -> None:
    pose = control.pose
    pose.physics_left -= 1
    if pose.physics_left > 0:
        return

    check_arm2_servo_joint_delta(
        command.label,
        pose.before_observation,
        observation,
        GRASP_SERVO_MAX_JOINT_DELTA_RAD,
    )
    state.active_episode.observation = observation
    state.active_episode.recorder.observer(
        command.label,
        observation,
        extract_arm2_qpos7(observation),
        pose.hold_hand_qpos6,
    )
    current_pose = _wrist_pose(observation)
    if current_pose.size < 7:
        if control.phase == EXECUTE_GRASP_SERVO:
            _fail(control, f"{command.label} response missing wrist pose")
            return
    else:
        pose.current_pose_world = current_pose
    pose.before_observation = None

    if control.phase == EXECUTE_GRASP_SERVO:
        pos_error = float(np.linalg.norm(current_pose[:3] - pose.waypoint[:3]))
        pose.request_index += 1
        if pos_error <= float(GRASP_SERVO_POS_TOL_M) or pose.request_index >= int(
            GRASP_SERVO_MAX_STEPS_PER_WAYPOINT
        ):
            pose.waypoint_index += 1
            pose.request_index = 0
            pose.waypoint = None
        if pose.waypoint_index >= pose.waypoint_count:
            _enter_progress_or_settle(state, control)
        return

    pose.waypoint = None
    control.step_index += 1
    metrics = _grasp_metrics_for_control(state, control)
    if control.phase == EXECUTE_GRASP_PROGRESS:
        if metrics[2] >= metrics[3] - float(
            GRASP_APPROACH_PROGRESS_TOL_M
        ) or control.step_index >= int(GRASP_APPROACH_PROGRESS_EXTRA_STEPS):
            _enter_grasp_settle_or_finish(state, control)
        return

    if metrics[0] <= float(GRASP_SERVO_POS_TOL_M) or control.step_index >= int(
        GRASP_FINAL_SETTLE_STEPS
    ):
        _finish_grasp(state, control)


def finish_execute_tick(
    state: CollectorEnvState,
    control: ExecuteControl,
    command: TickCommand,
    observation: dict[str, np.ndarray] | None,
) -> None:
    if control.phase == EXECUTE_THUMB_RAMP:
        if command.observe_after_tick:
            _record_joint_tick(state, command, observation)
        _finish_thumb_ramp(state, control)
        return

    if control.phase == EXECUTE_THUMB_HOLD:
        if command.observe_after_tick:
            _record_joint_tick(state, command, observation)
        _finish_thumb_hold(state, control)
        return

    if control.phase == EXECUTE_PREGRASP:
        if command.observe_after_tick:
            _record_joint_tick(state, command, observation)
        control.step_index += 1
        if control.step_index >= control.pregrasp_targets.shape[0]:
            print_execution_tracking(
                EXECUTE_PREGRASP,
                state.active_episode.observation,
                state.selected.pregrasp_plan,
                control.pregrasp_hand_target,
            )
            _enter_grasp(state, control)
        return

    _finish_pose_request(state, control, command, observation)
