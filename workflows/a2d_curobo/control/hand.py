"""Collection hand control; one prepare/finish cycle per physics tick."""

from __future__ import annotations

import numpy as np
from workflows.a2d_curobo.actions import extract_arm2_qpos7
from workflows.a2d_curobo.actions import extract_hand_qpos6
from workflows.a2d_curobo.actions import repeated_arm_hand_action
from workflows.a2d_curobo.control_math import LIFT_HOLD_SETTLE_STEPS
from workflows.a2d_curobo.hand_targets import planned_close_target_for_joint
from workflows.a2d_curobo.hand_targets import _build_squeeze_hand_qpos6
from workflows.a2d_curobo.hand_targets import _build_tight_close_hand_qpos6
from workflows.a2d_curobo.types import CollectorEnvState
from .state import (
    CLOSE_DONE,
    CLOSE_FAILED,
    CLOSE_FINAL_SETTLE,
    CLOSE_FOUR_FINGER_LOCK,
    CLOSE_LIFT_HOLD_SETTLE,
    CLOSE_MIDDLE,
    CLOSE_MIDDLE_SETTLE,
    CLOSE_SIDE,
    CLOSE_SQUEEZE,
    CLOSE_THUMB,
    CLOSE_THUMB_SETTLE,
    CloseControl,
    TickCommand,
    _record_due,
)


def _close_joint_spec(
    state: CollectorEnvState,
    control: CloseControl,
    joint_name: str,
) -> tuple[int, str, float] | None:
    spec = planned_close_target_for_joint(
        state.scene.joint_order,
        control.target,
        control.actual,
        joint_name,
        0.0,
    )
    if spec is None:
        return None
    return spec[0], joint_name, spec[1]


def _enter_close_middle(state: CollectorEnvState, control: CloseControl) -> None:
    spec = _close_joint_spec(state, control, "hand2_joint_link_3_1")
    if spec is None:
        _enter_close_thumb(state, control)
        return
    control.specs = [spec]
    control.round_index = 0
    control.repeat_index = 0
    control.current_action = None
    control.last_actual = control.actual.copy()
    control.stall_count = 0
    joint_index, _joint_name, target = spec
    if target <= float(control.actual[joint_index]) + 1e-4:
        control.command[joint_index] = float(control.actual[joint_index])
        control.phase = CLOSE_MIDDLE_SETTLE
        control.step_index = 0
    else:
        control.phase = CLOSE_MIDDLE


def _enter_close_thumb(state: CollectorEnvState, control: CloseControl) -> None:
    spec = _close_joint_spec(state, control, "hand2_joint_link_1_2")
    if spec is None:
        _enter_close_side(state, control)
        return
    control.specs = [spec]
    control.round_index = 0
    control.repeat_index = 0
    control.current_action = None
    control.last_actual = control.actual.copy()
    control.stall_count = 0
    joint_index, _joint_name, target = spec
    if target <= float(control.actual[joint_index]) + 1e-4:
        control.command[joint_index] = float(control.actual[joint_index])
        control.phase = CLOSE_THUMB_SETTLE
        control.step_index = 0
    else:
        control.phase = CLOSE_THUMB


def _enter_close_side(state: CollectorEnvState, control: CloseControl) -> None:
    specs = []
    active_indices: set[int] = set()
    for joint_name in (
        "hand2_joint_link_2_1",
        "hand2_joint_link_4_1",
        "hand2_joint_link_5_1",
    ):
        spec = _close_joint_spec(state, control, joint_name)
        if spec is None:
            continue
        specs.append(spec)
        joint_index, _joint_name, target = spec
        if target > float(control.actual[joint_index]) + 1e-4:
            active_indices.add(joint_index)
        else:
            control.command[joint_index] = float(control.actual[joint_index])
    control.specs = specs
    control.active_joint_indices = active_indices
    control.round_index = 0
    control.repeat_index = 0
    control.current_action = None
    control.last_actual = control.actual.copy()
    if active_indices:
        control.phase = CLOSE_SIDE
    else:
        _enter_close_final_settle(state, control)


def _enter_close_final_settle(
    state: CollectorEnvState,
    control: CloseControl,
) -> None:
    control.phase = CLOSE_FINAL_SETTLE
    control.step_index = 0
    control.repeat_index = 0
    control.current_action = None
    if int(control.settings.guarded_final_settle_steps) <= 0:
        _enter_four_finger_lock(state, control)


def _finish_four_finger_lock(
    state: CollectorEnvState,
    control: CloseControl,
) -> None:
    control.command[1:5] = np.maximum(
        control.command[1:5],
        control.actual[1:5],
    )
    control.round_index = 0
    _enter_squeeze_round(state, control)


def _enter_four_finger_lock(
    state: CollectorEnvState,
    control: CloseControl,
) -> None:
    control.phase = CLOSE_FOUR_FINGER_LOCK
    control.command[1:5] = control.target[1:5]
    control.repeat_index = 0
    control.current_action = None
    control.round_index = 0
    control.stall_count = 0
    control.last_error = float(np.max(np.abs(control.command[1:5] - control.actual[1:5])))
    if control.last_error <= float(control.settings.guarded_post_lock_error_eps_rad):
        _finish_four_finger_lock(state, control)


def _finalize_close_hold(
    state: CollectorEnvState,
    control: CloseControl,
) -> None:
    hold = control.command.copy()
    hold[1:6] = np.maximum(hold[1:6], control.actual[1:6])
    state.active_episode.hold_hand_qpos6 = hold
    control.command = hold.copy()
    control.hold_arm2 = extract_arm2_qpos7(state.active_episode.observation)[:7].copy()
    control.phase = CLOSE_LIFT_HOLD_SETTLE
    control.step_index = 0
    control.repeat_index = 0
    control.current_action = None
    if int(LIFT_HOLD_SETTLE_STEPS) <= 0:
        control.phase = CLOSE_DONE


def _enter_squeeze_round(
    state: CollectorEnvState,
    control: CloseControl,
) -> None:
    rounds = int(state.settings.squeeze_rounds)
    if control.round_index >= rounds:
        _finalize_close_hold(state, control)
        return
    start = control.actual.copy()
    target = _build_squeeze_hand_qpos6(
        start,
        control.command,
        state.settings.finger_squeeze_step_rad,
        state.settings.thumb_flex_squeeze_step_rad,
    )
    if float(np.max(np.abs(target - control.command))) <= 1e-4:
        _finalize_close_hold(state, control)
        return
    control.phase = CLOSE_SQUEEZE
    control.squeeze_start = start
    control.squeeze_target = target
    control.step_index = 0
    control.repeat_index = 0
    control.current_action = None


def start_close(
    state: CollectorEnvState,
    *,
    action_trace_stride: int,
) -> CloseControl:
    if state.scene is None or state.selected is None or state.active_episode is None:
        raise RuntimeError(f"env {state.env_id} close missing episode state")
    actual = extract_hand_qpos6(state.active_episode.observation)[:6].astype(
        np.float32,
        copy=True,
    )
    if actual.size < 6:
        return CloseControl(
            phase=CLOSE_FAILED,
            action_trace_stride=int(action_trace_stride),
            target=actual.copy(),
            actual=actual,
            command=actual.copy(),
            hold_arm2=np.asarray([], dtype=np.float32),
            settings=state.settings.hand,
            specs=[],
            active_joint_indices=set(),
            failure_reason="Observation has no valid right-hand qpos for hand close",
        )

    target = _build_tight_close_hand_qpos6(
        actual,
        state.selected.candidate.planned_hand_qpos6,
        state.settings.execution.finger_close_extra_rad,
        state.settings.execution.thumb_flex_close_extra_rad,
    ).astype(np.float32, copy=False)
    control = CloseControl(
        phase=CLOSE_MIDDLE,
        action_trace_stride=int(action_trace_stride),
        target=target,
        actual=actual,
        command=actual.copy(),
        hold_arm2=extract_arm2_qpos7(state.active_episode.observation)[:7].copy(),
        settings=state.settings.hand,
        specs=[],
        active_joint_indices=set(),
    )
    _enter_close_middle(state, control)
    return control


def _prepare_close_action(
    state: CollectorEnvState,
    control: CloseControl,
    *,
    repeat_steps: int,
    label: str,
    record_arm_target: bool = False,
) -> TickCommand:
    if control.current_action is None:
        control.current_action = repeated_arm_hand_action(
            state.active_episode.observation,
            control.hold_arm2,
            control.command,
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
        arm2_target=control.hold_arm2 if record_arm_target else None,
        hand_target=control.command.copy(),
    )


def _prepare_single_joint_close(
    state: CollectorEnvState,
    control: CloseControl,
) -> TickCommand:
    joint_index, joint_name, target = control.specs[0]
    if control.current_action is None:
        current_command = max(
            float(control.command[joint_index]),
            float(control.actual[joint_index]),
        )
        if current_command >= target - 1e-4:
            control.phase = (
                CLOSE_MIDDLE_SETTLE if control.phase == CLOSE_MIDDLE else CLOSE_THUMB_SETTLE
            )
            control.step_index = 0
            return prepare_close_tick(state, control)
        step_delta = (
            control.settings.guarded_main_close_step_rad
            if control.phase == CLOSE_MIDDLE
            else control.settings.guarded_side_close_step_rad
        )
        control.command[joint_index] = min(
            target,
            current_command + float(step_delta),
        )
    repeat_steps = (
        int(control.settings.guarded_main_close_repeat_steps)
        if control.phase == CLOSE_MIDDLE
        else int(control.settings.guarded_side_close_repeat_steps)
    )
    return _prepare_close_action(
        state,
        control,
        repeat_steps=repeat_steps,
        label=f"guarded close {joint_name}",
    )


def _prepare_side_close(
    state: CollectorEnvState,
    control: CloseControl,
) -> TickCommand:
    if control.current_action is None:
        changed = False
        for joint_index, _joint_name, target in control.specs:
            if joint_index not in control.active_joint_indices:
                continue
            current_command = max(
                float(control.command[joint_index]),
                float(control.actual[joint_index]),
            )
            if current_command >= target - 1e-4:
                control.active_joint_indices.discard(joint_index)
                continue
            control.command[joint_index] = min(
                target,
                current_command + float(control.settings.guarded_side_close_step_rad),
            )
            changed = True
        if not control.active_joint_indices or not changed:
            _enter_close_final_settle(state, control)
            return prepare_close_tick(state, control)
    return _prepare_close_action(
        state,
        control,
        repeat_steps=int(control.settings.guarded_side_close_repeat_steps),
        label="guarded close side after thumb",
    )


def _prepare_squeeze(
    state: CollectorEnvState,
    control: CloseControl,
) -> TickCommand:
    if control.current_action is None:
        fraction = float(control.step_index + 1) / float(int(state.settings.squeeze_steps))
        control.command = (
            (1.0 - fraction) * control.squeeze_start + fraction * control.squeeze_target
        ).astype(np.float32)
    return _prepare_close_action(
        state,
        control,
        repeat_steps=int(state.settings.squeeze_repeat_steps),
        label=(
            f"finger squeeze {control.round_index + 1}/" f"{int(state.settings.squeeze_rounds)}"
        ),
    )


def prepare_close_tick(
    state: CollectorEnvState,
    control: CloseControl,
) -> TickCommand | None:
    if control.done or control.failed:
        return None
    if control.phase in (CLOSE_MIDDLE, CLOSE_THUMB):
        return _prepare_single_joint_close(state, control)
    if control.phase == CLOSE_SIDE:
        return _prepare_side_close(state, control)
    if control.phase == CLOSE_FOUR_FINGER_LOCK:
        return _prepare_close_action(
            state,
            control,
            repeat_steps=int(control.settings.guarded_side_close_repeat_steps),
            label="final four-finger lock",
        )
    if control.phase == CLOSE_SQUEEZE:
        return _prepare_squeeze(state, control)

    labels = {
        CLOSE_MIDDLE_SETTLE: "guarded settle hand2_joint_link_3_1",
        CLOSE_THUMB_SETTLE: "guarded settle hand2_joint_link_1_2",
        CLOSE_FINAL_SETTLE: "final lock settle",
        CLOSE_LIFT_HOLD_SETTLE: "lift-hold-settle",
    }
    return _prepare_close_action(
        state,
        control,
        repeat_steps=1,
        label=labels[control.phase],
        record_arm_target=control.phase == CLOSE_LIFT_HOLD_SETTLE,
    )


def _finish_close_observation(
    state: CollectorEnvState,
    control: CloseControl,
    command: TickCommand,
    observation: dict[str, np.ndarray],
) -> None:
    state.active_episode.observation = observation
    control.actual = extract_hand_qpos6(observation)[:6].astype(
        np.float32,
        copy=True,
    )
    state.active_episode.recorder.observer(
        command.label,
        observation,
        command.arm2_target,
        command.hand_target,
    )


def _repeat_finished(control: CloseControl, repeat_steps: int) -> bool:
    control.repeat_index += 1
    if control.repeat_index < repeat_steps:
        return False
    control.repeat_index = 0
    control.current_action = None
    return True


def _finish_single_joint_close(
    state: CollectorEnvState,
    control: CloseControl,
) -> None:
    middle = control.phase == CLOSE_MIDDLE
    repeat_steps = (
        int(control.settings.guarded_main_close_repeat_steps)
        if middle
        else int(control.settings.guarded_side_close_repeat_steps)
    )
    if not _repeat_finished(control, repeat_steps):
        return
    joint_index, _joint_name, target = control.specs[0]
    actual_value = float(control.actual[joint_index])
    progress = actual_value - float(control.last_actual[joint_index])
    at_target = float(control.command[joint_index]) >= target - 1e-4
    progress_eps = float(control.settings.guarded_close_progress_eps_rad)
    stall_rounds = int(
        control.settings.guarded_close_stall_rounds
        if middle
        else control.settings.guarded_thumb_close_stall_rounds
    )
    if control.round_index > 0 and progress < progress_eps and not at_target:
        control.stall_count += 1
    else:
        control.stall_count = 0
    control.last_actual = control.actual.copy()
    control.round_index += 1
    max_rounds = max(1, int(control.settings.guarded_close_max_rounds))
    if (
        at_target
        or control.stall_count >= max(1, stall_rounds)
        or control.round_index >= max_rounds
    ):
        control.phase = CLOSE_MIDDLE_SETTLE if middle else CLOSE_THUMB_SETTLE
        control.step_index = 0


def _finish_side_close(
    state: CollectorEnvState,
    control: CloseControl,
) -> None:
    repeat_steps = int(control.settings.guarded_side_close_repeat_steps)
    if not _repeat_finished(control, repeat_steps):
        return
    for joint_index, _joint_name, target in control.specs:
        if joint_index not in control.active_joint_indices:
            continue
        progress = float(control.actual[joint_index] - control.last_actual[joint_index])
        at_target = float(control.command[joint_index]) >= target - 1e-4
        if (
            control.round_index > 0
            and progress < float(control.settings.guarded_close_progress_eps_rad)
            and not at_target
        ) or at_target:
            control.active_joint_indices.discard(joint_index)
    control.last_actual = control.actual.copy()
    control.round_index += 1
    if not control.active_joint_indices or control.round_index >= max(
        1, int(control.settings.guarded_close_max_rounds)
    ):
        _enter_close_final_settle(state, control)


def _finish_four_lock(
    state: CollectorEnvState,
    control: CloseControl,
) -> None:
    repeat_steps = int(control.settings.guarded_side_close_repeat_steps)
    if not _repeat_finished(control, repeat_steps):
        return
    error = float(np.max(np.abs(control.command[1:5] - control.actual[1:5])))
    progress = control.last_error - error
    control.round_index += 1
    if error <= float(control.settings.guarded_post_lock_error_eps_rad):
        _finish_four_finger_lock(state, control)
        return
    if progress < float(control.settings.guarded_post_lock_progress_eps_rad):
        control.stall_count += 1
    else:
        control.stall_count = 0
    control.last_error = error
    max_rounds = min(
        12,
        max(4, int(control.settings.guarded_post_lock_max_rounds)),
    )
    if (
        control.stall_count >= max(1, int(control.settings.guarded_post_lock_stall_rounds))
        or control.round_index >= max_rounds
    ):
        _finish_four_finger_lock(state, control)


def _finish_squeeze(
    state: CollectorEnvState,
    control: CloseControl,
) -> None:
    if not _repeat_finished(control, int(state.settings.squeeze_repeat_steps)):
        return
    control.step_index += 1
    if control.step_index < int(state.settings.squeeze_steps):
        return
    control.command = control.squeeze_target.copy()
    control.round_index += 1
    _enter_squeeze_round(state, control)


def finish_close_tick(
    state: CollectorEnvState,
    control: CloseControl,
    command: TickCommand,
    observation: dict[str, np.ndarray] | None,
) -> None:
    if command.observe_after_tick:
        _finish_close_observation(state, control, command, observation)

    if control.phase in (CLOSE_MIDDLE, CLOSE_THUMB):
        _finish_single_joint_close(state, control)
        return
    if control.phase == CLOSE_SIDE:
        _finish_side_close(state, control)
        return
    if control.phase == CLOSE_FOUR_FINGER_LOCK:
        _finish_four_lock(state, control)
        return
    if control.phase == CLOSE_SQUEEZE:
        _finish_squeeze(state, control)
        return

    control.current_action = None
    control.repeat_index = 0
    control.step_index += 1
    if control.phase == CLOSE_MIDDLE_SETTLE:
        if control.step_index >= int(control.settings.guarded_main_settle_steps):
            control.command = np.maximum(control.command, control.actual).astype(
                np.float32,
                copy=False,
            )
            _enter_close_thumb(state, control)
        return
    if control.phase == CLOSE_THUMB_SETTLE:
        if control.step_index >= int(control.settings.guarded_thumb_settle_steps):
            _enter_close_side(state, control)
        return
    if control.phase == CLOSE_FINAL_SETTLE:
        if control.step_index >= int(control.settings.guarded_final_settle_steps):
            _enter_four_finger_lock(state, control)
        return
    if control.step_index >= int(LIFT_HOLD_SETTLE_STEPS):
        control.phase = CLOSE_DONE
