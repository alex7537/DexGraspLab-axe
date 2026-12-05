"""Collection lift control; one prepare/finish cycle per physics tick."""

from __future__ import annotations

import numpy as np
from workflows.a2d_curobo.actions import extract_arm2_qpos7
from workflows.a2d_curobo.control_math import LIFT_COMMITTED_PROGRESS_EPS_M
from workflows.a2d_curobo.control_math import LIFT_SERVO_MAX_STEPS_PER_WAYPOINT
from workflows.a2d_curobo.control_math import LIFT_SERVO_Z_TOL_M
from workflows.a2d_curobo.control_math import check_arm2_servo_joint_delta
from workflows.a2d_curobo.geometry import _pose_error
from workflows.a2d_curobo.types import CollectorEnvState
from .state import LIFT_DONE, LIFT_SERVO, LiftControl, PoseServoControl, TickCommand, _wrist_pose


def _finish_lift(state: CollectorEnvState, control: LiftControl) -> None:
    pose = control.pose
    final_pose = _wrist_pose(state.active_episode.observation)
    if final_pose.size < 7:
        control.failure_reason = "lift response missing wrist pose"
        control.phase = LIFT_DONE
        return
    pos_err_m, _rot_err_rad = _pose_error(final_pose, pose.target_pose_world)
    if not np.isfinite(pos_err_m) or pos_err_m > float(
        state.settings.execution.lift_wrist_pos_tol_m
    ):
        control.failure_reason = (
            f"lift rejected by wrist position: pos_err={pos_err_m:.4f}m "
            f"> {float(state.settings.execution.lift_wrist_pos_tol_m):.4f}m"
        )
        control.phase = LIFT_DONE
        return
    state.active_episode.recorder.observer(
        "lift",
        state.active_episode.observation,
        extract_arm2_qpos7(state.active_episode.observation),
        pose.hold_hand_qpos6,
    )
    actual_delta_z = float(final_pose[2] - pose.start_pose_world[2])
    if actual_delta_z <= float(LIFT_COMMITTED_PROGRESS_EPS_M):
        print(
            f"[a2d-curobo-inprocess] env {state.env_id} lift wrist progress "
            f"is small; defer success to object height: {actual_delta_z:.4f}m"
        )
    control.phase = LIFT_DONE


def start_lift(
    state: CollectorEnvState,
    *,
    pose_request_ticks: int,
) -> LiftControl:
    if state.active_episode is None or state.active_episode.hold_hand_qpos6 is None:
        raise RuntimeError(f"env {state.env_id} lift missing hold state")
    if float(state.settings.execution.lift_offset_m) <= 0.0:
        return LiftControl(
            phase=LIFT_DONE,
            pose_request_ticks=int(pose_request_ticks),
            pose=None,
        )
    start_pose = _wrist_pose(state.active_episode.observation)
    if start_pose.size < 7:
        return LiftControl(
            phase=LIFT_DONE,
            pose_request_ticks=int(pose_request_ticks),
            pose=None,
            failure_reason="lift missing current wrist pose",
        )
    target_pose = start_pose.copy()
    target_pose[2] += float(state.settings.execution.lift_offset_m)
    return LiftControl(
        phase=LIFT_SERVO,
        pose_request_ticks=int(pose_request_ticks),
        pose=PoseServoControl(
            start_pose_world=start_pose.copy(),
            current_pose_world=start_pose.copy(),
            target_pose_world=target_pose,
            hold_hand_qpos6=np.asarray(
                state.active_episode.hold_hand_qpos6,
                dtype=np.float32,
            )
            .reshape(-1)[:6]
            .copy(),
            waypoint_count=max(
                1,
                int(np.ceil(float(state.settings.execution.lift_offset_m) / 0.0125)),
            ),
        ),
    )


def prepare_lift_tick(
    state: CollectorEnvState,
    control: LiftControl,
) -> TickCommand | None:
    if control.done:
        return None
    pose = control.pose
    request_start = pose.physics_left == 0
    if request_start:
        if pose.waypoint is None:
            fraction = float(pose.waypoint_index + 1) / float(pose.waypoint_count)
            waypoint = pose.current_pose_world.copy()
            waypoint[:2] = pose.start_pose_world[:2]
            waypoint[2] = float(
                pose.start_pose_world[2]
                + (pose.target_pose_world[2] - pose.start_pose_world[2]) * fraction
            )
            pose.waypoint = waypoint
        pose.before_observation = state.active_episode.observation
        pose.physics_left = control.pose_request_ticks
    request_complete = pose.physics_left == 1
    return TickCommand(
        env_id=state.env_id,
        wrist_pose_world=pose.waypoint.copy() if request_start else None,
        hand_qpos6=pose.hold_hand_qpos6,
        observe_after_tick=request_complete,
        record_after_tick=request_complete,
        label=LIFT_SERVO,
        hand_target=pose.hold_hand_qpos6,
    )


def finish_lift_tick(
    state: CollectorEnvState,
    control: LiftControl,
    command: TickCommand,
    observation: dict[str, np.ndarray] | None,
) -> None:
    pose = control.pose
    pose.physics_left -= 1
    if pose.physics_left > 0:
        return
    check_arm2_servo_joint_delta(
        LIFT_SERVO,
        pose.before_observation,
        observation,
        float(state.settings.execution.lift_max_joint_delta_rad),
    )
    state.active_episode.observation = observation
    state.active_episode.recorder.observer(
        LIFT_SERVO,
        observation,
        extract_arm2_qpos7(observation),
        pose.hold_hand_qpos6,
    )
    current_pose = _wrist_pose(observation)
    if current_pose.size < 7:
        control.failure_reason = "lift-servo response missing wrist pose"
        control.phase = LIFT_DONE
        return
    pose.current_pose_world = current_pose
    pose.before_observation = None
    z_error = abs(float(current_pose[2] - pose.waypoint[2]))
    pose.request_index += 1
    if z_error <= float(LIFT_SERVO_Z_TOL_M) or pose.request_index >= int(
        LIFT_SERVO_MAX_STEPS_PER_WAYPOINT
    ):
        pose.waypoint_index += 1
        pose.request_index = 0
        pose.waypoint = None
    if pose.waypoint_index >= pose.waypoint_count:
        _finish_lift(state, control)
