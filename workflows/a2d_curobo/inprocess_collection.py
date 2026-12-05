from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field, replace
import os
import json
from pathlib import Path
import signal
import time
import traceback
from typing import Any

import numpy as np
import torch

from workflows.a2d_curobo.config import APPROACH_ANGLES_RAD

from workflows.a2d_curobo.monitoring import (
    _configure_run_log,
    _console,
    terminal_out,
    terminal_err,
)
from workflows.a2d_curobo.workers import (
    _make_planning_executor,
    _make_sampling_executor,
    _shutdown_process_pool,
)

from workflows.a2d_curobo.candidates import OBJECT_LOCAL_PAIR_CACHE_SIZE
from workflows.a2d_curobo.control_math import (
    SUCCESS_LIFT_HEIGHT_M,
    runtime_grasp_target_pose_world,
)
from workflows.a2d_curobo.control import (
    CloseControl,
    ExecuteControl,
    LiftControl,
    TickCommand,
    finish_close_tick,
    finish_execute_tick,
    finish_lift_tick,
    prepare_close_tick,
    prepare_execute_tick,
    prepare_lift_tick,
    start_close,
    start_execute,
    start_lift,
)
from workflows.a2d_curobo.kinematics import (
    sync_joint_value_limits_from_observation,
)
from workflows.a2d_curobo.hand_data import normalize_hand_gt_data, select_object_name
from workflows.a2d_curobo.planning import (
    _pending_runtime_plan,
    _print_plan_summary,
    pregrasp_plan_reject_reason,
)
from workflows.a2d_curobo.recording import (
    SaveJob,
    write_save_job,
    detach_successful_episode,
)
from workflows.a2d_curobo.scene import (
    SharedHandResources,
    _build_scene_context,
    _build_shared_hand_resources,
    _object_bbox_world,
)
from workflows.a2d_curobo.planning_process import (
    PlanningEnvInput,
    PlanningTask,
    plan_candidates,
)
from workflows.a2d_curobo.monitoring import (
    CollectionProgress,
    Snapshot,
    format_duration,
)
from workflows.a2d_curobo.sampling_process import (
    HAND_GT_FIELDS,
    SamplingTask,
    sample_candidates,
)
from workflows.a2d_curobo.types import (
    CollectorEnvState,
    clear_collector_state,
)


RESET_SETTLE_TICKS = 200
MAX_CONSECUTIVE_WORKER_FAILURES = 3

RESET_PENDING = "reset-pending"
SETTLING = "settling"
READY_SAMPLE = "ready-sample"
SAMPLING = "sampling"
WAITING_PLAN = "waiting-plan"
PLANNING = "planning"
READY_EXECUTE = "ready-execute"
EXECUTING = "executing"
CLOSING = "closing"
LIFTING = "lifting"
IDLE = "idle"


_FAILURE_KEYS = (
    ("found no executable pregrasp plan", "no_plan"),
    ("found no grasp candidates", "no_candidates"),
    ("invalid scene", "invalid_scene"),
    ("sampling worker", "sampling_worker"),
    ("lift below success threshold", "lift_low"),
    ("lift rejected by wrist position", "lift_wrist_err"),
    ("grasp not close-ready", "grasp_not_ready"),
    ("wrist pose", "missing_wrist_pose"),
    ("qpos", "missing_hand_qpos"),
)


def _failure_key(reason: str) -> str:
    for marker, key in _FAILURE_KEYS:
        if marker in reason:
            return key
    return "other"


def _grasp_commit_queue_task(state: CollectorEnvState) -> Any | None:
    _print_plan_summary(state.planned_candidates)
    for rank, item in enumerate(state.planned_candidates, start=1):
        trajectory = np.asarray(item.pregrasp_plan.trajectory, dtype=np.float64)
        if not item.pregrasp_plan.success or trajectory.size == 0:
            continue
        if pregrasp_plan_reject_reason(item.pregrasp_plan) is not None:
            continue
        grasp_target = runtime_grasp_target_pose_world(item.candidate)
        print(
            f"[a2d-curobo-inprocess] env {state.env_id} commit "
            f"rank={rank} candidate={item.index}"
        )
        return replace(
            item,
            grasp_plan=_pending_runtime_plan(
                np.asarray(grasp_target, dtype=np.float32).reshape(7),
                status="DEFERRED_TO_ACTUAL_PREGRASP",
            ),
        )
    return None


class CollectionConfigError(RuntimeError):
    """A run setting the hardware cannot support; reported without a traceback."""


@dataclass
class CollectionCounters:
    failures: Counter[str] = field(default_factory=Counter)
    execution_failures: int = 0


@dataclass
class InprocessEnvState:
    collector: CollectorEnvState
    counters: CollectionCounters = field(default_factory=CollectionCounters)
    phase: str = RESET_PENDING
    settle_left: int = 0
    control: ExecuteControl | CloseControl | LiftControl | None = None


def _make_states(args: argparse.Namespace, counters: CollectionCounters) -> list[InprocessEnvState]:
    output_root = Path(args.output_dir)
    states = []
    for env_id in range(int(args.num_envs)):
        output_dir = output_root if int(args.num_envs) == 1 else output_root / f"env_{env_id:03d}"
        collector = CollectorEnvState(
            env_id=env_id,
            object_name=str(args.object_name),
            candidate_pairs=int(args.candidate_pairs),
            batch_size=int(args.batch_size),
            output_dir=output_dir,
        )
        states.append(InprocessEnvState(collector=collector, counters=counters))
    return states


def _begin_reset(base_env: Any, states: list[InprocessEnvState]) -> None:
    if not states:
        return
    env_ids = [state.collector.env_id for state in states]
    base_env.reset_envs(env_ids)
    for state in states:
        clear_collector_state(state.collector)
        state.phase = SETTLING
        state.settle_left = RESET_SETTLE_TICKS
        state.control = None


def _build_scene(
    state: InprocessEnvState,
    static_gt_data: dict[str, Any],
    shared_hand_resources: SharedHandResources,
    object_pose_world: np.ndarray,
) -> None:
    gt_data = dict(static_gt_data)
    gt_data["poses"] = dict(static_gt_data.get("poses", {}))
    gt_data["poses"]["object1"] = object_pose_world.copy()
    gt_data["poses"]["target"] = object_pose_world.copy()
    state.collector.scene = _build_scene_context(
        state.collector.object_name,
        state.collector.reset_observation,
        gt_data,
        shared_hand_resources,
    )


def _sampling_task(state: InprocessEnvState) -> SamplingTask:
    collector = state.collector
    scene = collector.scene
    # Every attempt starts from a freshly settled scene. Failed planning resets
    # the environment; there is no second sampling round on that same scene.
    return SamplingTask(
        env_id=collector.env_id,
        object_pose_world=scene.object_pose_world,
        open_hand_qpos6=scene.open_hand_qpos6,
        table_height_world=scene.table_height_world,
        pair_start_index=0,
        pair_count=min(collector.candidate_pairs, int(OBJECT_LOCAL_PAIR_CACHE_SIZE)),
        batch_size=collector.batch_size,
        selection_mode="quality",
        approach_angles_rad=tuple(APPROACH_ANGLES_RAD),
        pregrasp_backoff_m=collector.settings.execution.pregrasp_backoff_m,
    )


def _planning_task(
    collectors: list[CollectorEnvState],
    args: argparse.Namespace,
) -> PlanningTask:
    return PlanningTask(
        envs=tuple(
            PlanningEnvInput(
                env_id=int(collector.env_id),
                observation=collector.scene.observation,
                joint_order=tuple(collector.scene.joint_order),
                table_height_world=float(collector.scene.table_height_world),
                object_bbox_world=_object_bbox_world(collector.scene),
                sampled_candidates=list(collector.sampled_candidates or []),
            )
            for collector in collectors
        ),
        planning_batch_envs=int(args.planning_batch_envs),
        fast_pregrasp_planning=bool(args.fast_pregrasp_planning),
    )


def _route_reset(state: InprocessEnvState, reason: str) -> None:
    if state.phase in (EXECUTING, CLOSING, LIFTING):
        state.counters.execution_failures += 1
    state.counters.failures[_failure_key(str(reason))] += 1
    state.phase = RESET_PENDING
    state.control = None
    print(f"[a2d-curobo-inprocess] env {state.collector.env_id} {reason}")


def _submit_sampling(
    state: InprocessEnvState,
    executor: ProcessPoolExecutor,
    futures: dict[Future, tuple[InprocessEnvState, SamplingTask, int]],
    task: SamplingTask | None = None,
    attempt: int = 0,
) -> None:
    """Submit a sampling task; a retry passes the original task unchanged."""
    if task is None:
        task = _sampling_task(state)
    state.phase = SAMPLING
    futures[executor.submit(sample_candidates, task)] = (state, task, int(attempt))


def _active_control_count(states: list[InprocessEnvState]) -> int:
    return sum(state.phase in (EXECUTING, CLOSING, LIFTING) for state in states)


def _prepare_control_command(state: InprocessEnvState) -> TickCommand | None:
    if state.phase == EXECUTING:
        return prepare_execute_tick(state.collector, state.control)
    if state.phase == CLOSING:
        return prepare_close_tick(state.collector, state.control)
    if state.phase == LIFTING:
        return prepare_lift_tick(state.collector, state.control)
    return None


def _finish_control_command(
    state: InprocessEnvState,
    command: TickCommand,
    observation: dict[str, np.ndarray] | None,
    *,
    action_trace_stride: int,
    pose_request_ticks: int,
) -> bool:
    if state.phase == EXECUTING:
        control = state.control
        finish_execute_tick(state.collector, control, command, observation)
        if control.failed:
            _route_reset(state, control.failure_reason)
        elif control.done:
            close = start_close(
                state.collector,
                action_trace_stride=action_trace_stride,
            )
            state.control = close
            state.phase = CLOSING
            if close.failed:
                _route_reset(state, close.failure_reason)
            elif close.done:
                lift = start_lift(
                    state.collector,
                    pose_request_ticks=pose_request_ticks,
                )
                state.control = lift
                state.phase = LIFTING
                return lift.done
        return False

    if state.phase == CLOSING:
        control = state.control
        finish_close_tick(state.collector, control, command, observation)
        if control.failed:
            _route_reset(state, control.failure_reason)
        elif control.done:
            lift = start_lift(
                state.collector,
                pose_request_ticks=pose_request_ticks,
            )
            state.control = lift
            state.phase = LIFTING
            return lift.done
        return False

    control = state.control
    finish_lift_tick(state.collector, control, command, observation)
    return control.done


class _CollectionRunner:

    def __init__(self, base_env, args, render_gui):
        self.base_env = base_env
        self.args = args
        self.render_gui = render_gui
        self.output_root = Path(self.args.output_dir)
        self.output_root.mkdir(parents=True, exist_ok=False)
        self.log_level = str(getattr(self.args, "log_level", "info"))
        self.log_path = _configure_run_log(self.output_root, self.log_level)
        self.counters = CollectionCounters()
        self.status_every_s = max(1.0, float(getattr(self.args, "status_every", 30.0)))
        self.cameras = self.args.camera_mode.upper() if self.args.record_cameras else "no cameras"
        _console(
            f"[datagen] {int(self.args.num_envs)} envs · {self.cameras} · target {int(self.args.episodes)} trajectories · output {self.output_root}"
        )
        _console(f"[datagen] Detailed log: {self.log_path}")
        self.tensorboard_dir = (
            self.output_root / "tensorboard"
            if bool(getattr(self.args, "tensorboard", True))
            else None
        )
        if self.tensorboard_dir is not None:
            _console(f"[datagen] Live charts: tensorboard --logdir {self.tensorboard_dir}")
        self.states = _make_states(self.args, self.counters)
        (self.output_root / "control_settings.json").write_text(
            json.dumps(asdict(self.states[0].collector.settings), indent=2) + "\n",
            encoding="utf-8",
        )
        self.states_by_env = {state.collector.env_id: state for state in self.states}
        self.target_episodes = int(self.args.episodes)
        self.max_attempts = max(0, int(getattr(self.args, "max_attempts", 0)))
        self.max_collection_s = max(0.0, float(getattr(self.args, "max_minutes", 0.0))) * 60.0
        self.action_trace_stride = 4 if bool(self.base_env._has_robot_cameras) else 1
        self.pose_request_ticks = int(self.base_env.cfg.decimation)
        self.sampling_executor: ProcessPoolExecutor | None = None
        self.sampling_initargs: tuple[Any, ...] | None = None
        self.sampling_futures: dict[Future, tuple[InprocessEnvState, SamplingTask, int]] = {}
        self.planning_executor: ProcessPoolExecutor | None = None
        self.planning_future: Future | None = None
        self.planning_collectors: list[CollectorEnvState] = []
        self.planning_submitted_s = 0.0
        self.save_executor = ThreadPoolExecutor(max_workers=2)
        self.save_futures: dict[Future, SaveJob] = {}
        self.static_gt_data: dict[str, Any] | None = None
        self.shared_hand_resources: SharedHandResources | None = None
        self.success_total = 0
        self.saved_total = 0
        self.tick_count = 0
        self.status_tick_count = 0
        self.started_s = time.perf_counter()
        self.last_status_s = self.started_s
        self.last_view_s = self.started_s
        self.planned_envs_total = 0
        self.planning_attempts_total = 0
        self.sampling_consecutive_failures = 0
        self.planning_consecutive_failures = 0
        self.stop_requested = False
        self.stop_reason: str | None = None
        self.aborted = False
        self.old_sigint = signal.signal(signal.SIGINT, self.request_stop)
        self.old_sigterm = signal.signal(signal.SIGTERM, self.request_stop)
        _begin_reset(self.base_env, self.states)
        self.progress: CollectionProgress | None = None

    def request_stop(self, signum: int, _frame: Any) -> None:
        if not self.stop_requested:
            self.stop_requested = True
            terminal_err().write(
                f"\n[datagen] received signal {signum}; stopping workers and closing files ...\n"
            )
            terminal_err().flush()

    def snapshot(self) -> Snapshot:
        finished_executions = self.success_total + self.counters.execution_failures
        return Snapshot(
            saved=self.saved_total,
            successful=self.success_total,
            target=self.target_episodes,
            elapsed_s=time.perf_counter() - self.started_s,
            ticks=self.tick_count,
            execution_success=(
                100.0 * self.success_total / finished_executions if finished_executions else None
            ),
            planning_success=(
                100.0 * self.planned_envs_total / self.planning_attempts_total
                if self.planning_attempts_total
                else None
            ),
            envs={
                "settling": sum((state.phase == SETTLING for state in self.states)),
                "sampling": sum((state.phase in (READY_SAMPLE, SAMPLING) for state in self.states)),
                "planning": sum(
                    (
                        state.phase in (WAITING_PLAN, PLANNING, READY_EXECUTE)
                        for state in self.states
                    )
                ),
                "executing": sum(
                    (state.phase in (EXECUTING, CLOSING, LIFTING) for state in self.states)
                ),
            },
            failures=Counter(self.counters.failures),
        )

    def restart_sampling_pool(
        self,
        exc: Exception,
        traceback_text: str,
        retry_tasks: list[tuple[InprocessEnvState, SamplingTask, int]],
    ) -> None:
        """Replace the sampling pool and resubmit every unfinished task unchanged."""
        self.sampling_consecutive_failures += 1
        print(f"[a2d-curobo-inprocess] sampling worker failed: {type(exc).__name__}: {exc}")
        print(traceback_text)
        terminal_err().write(traceback_text)
        terminal_err().flush()
        for future, pending in self.sampling_futures.items():
            future.cancel()
            retry_tasks.append(pending)
        self.sampling_futures.clear()
        _shutdown_process_pool(self.sampling_executor, force=True)
        self.sampling_executor = None
        if self.sampling_consecutive_failures >= MAX_CONSECUTIVE_WORKER_FAILURES:
            raise CollectionConfigError(
                f"Sampling process pool failed {self.sampling_consecutive_failures} consecutive times; see {self.log_path}."
            ) from exc
        if self.sampling_initargs is None:
            raise RuntimeError("Sampling process pool failed before initialization") from exc
        self.sampling_executor = _make_sampling_executor(
            int(self.args.sampling_processes), self.sampling_initargs
        )
        for state, task, attempt in retry_tasks:
            _submit_sampling(state, self.sampling_executor, self.sampling_futures, task, attempt)
        _console(
            f"[datagen] Sampling process pool restarted ({self.sampling_consecutive_failures}/{MAX_CONSECUTIVE_WORKER_FAILURES}); resubmitted {len(retry_tasks)} unchanged task(s)."
        )

    def restart_planning_pool(self, exc: BaseException, traceback_text: str) -> None:
        self.planning_consecutive_failures += 1
        terminal_err().write(traceback_text)
        terminal_err().flush()
        for collector in self.planning_collectors:
            _route_reset(
                self.states_by_env[collector.env_id],
                f"planning worker failed: {type(exc).__name__}: {exc}",
            )
        self.planning_future = None
        self.planning_collectors = []
        _shutdown_process_pool(self.planning_executor, force=True)
        self.planning_executor = None
        if self.planning_consecutive_failures >= MAX_CONSECUTIVE_WORKER_FAILURES:
            raise CollectionConfigError(
                f"Planning process failed {self.planning_consecutive_failures} consecutive times; see {self.log_path}."
            ) from exc
        self.planning_executor = _make_planning_executor(
            None if self.log_level == "debug" else str(self.log_path)
        )
        _console(
            f"[datagen] Planning process restarted ({self.planning_consecutive_failures}/{MAX_CONSECUTIVE_WORKER_FAILURES}); cuRobo will reload before the next batch."
        )

    def _drain_and_check_limits(self):
        for future in [future for future in self.save_futures if future.done()]:
            future.result()
            self.save_futures.pop(future)
            self.saved_total += 1
        if self.success_total >= self.target_episodes:
            for future in self.save_futures:
                future.result()
                self.saved_total += 1
            return True
        completed_attempts = self.success_total + sum(self.counters.failures.values())
        collection_elapsed_s = time.perf_counter() - self.started_s
        if self.max_attempts and completed_attempts >= self.max_attempts:
            self.stop_reason = f"attempt limit reached: {completed_attempts}/{self.max_attempts} with {self.success_total}/{self.target_episodes} successes"
            return True
        if self.max_collection_s and collection_elapsed_s >= self.max_collection_s:
            self.stop_reason = f"time limit reached: {collection_elapsed_s / 60.0:.2f}/{self.max_collection_s / 60.0:.2f} min with {self.success_total}/{self.target_episodes} successes"
            return True
        return False

    def _poll_sampling(self):
        sampling_retry: (
            tuple[Exception, str, list[tuple[InprocessEnvState, SamplingTask, int]]] | None
        ) = None
        for future in [future for future in self.sampling_futures if future.done()]:
            state, task, attempt = self.sampling_futures.pop(future)
            try:
                result = future.result()
            except Exception as exc:
                traceback_text = traceback.format_exc()
                if attempt >= 1:
                    print(
                        f"[a2d-curobo-inprocess] env {state.collector.env_id} sampling task failed again after a fresh worker pool: {type(exc).__name__}: {exc}"
                    )
                    print(traceback_text)
                    raise CollectionConfigError(
                        f"Sampling task for env {state.collector.env_id} failed in two worker pools; see {self.log_path}."
                    ) from exc
                sampling_retry = (exc, traceback_text, [(state, task, attempt + 1)])
                break
            self.sampling_consecutive_failures = 0
            collector = state.collector
            collector.sampled_candidates = result.candidates
            if collector.sampled_candidates:
                state.phase = WAITING_PLAN
            else:
                _route_reset(state, "found no grasp candidates; reset")
        if sampling_retry is not None:
            self.restart_sampling_pool(*sampling_retry)
            return True
        return False

    def _poll_planning(self):
        if self.planning_future is not None and self.planning_future.done():
            try:
                planning_result = self.planning_future.result()
            except torch.OutOfMemoryError as exc:
                print(traceback.format_exc())
                raise CollectionConfigError(
                    f"GPU ran out of memory while planning {int(self.args.planning_batch_envs)} environments at once ({int(self.args.num_envs)} envs share this GPU). Lower --planning-batch-envs (e.g. 8) or --num-envs. Details are in {self.log_path}."
                ) from exc
            except BrokenProcessPool as exc:
                self.restart_planning_pool(exc, traceback.format_exc())
                return True
            except ValueError as exc:
                if "too many values to unpack" not in str(exc):
                    raise
                self.restart_planning_pool(exc, traceback.format_exc())
                return True
            self.planning_consecutive_failures = 0
            roundtrip_s = time.perf_counter() - self.planning_submitted_s
            self.planning_future = None
            planned_count = 0
            for collector in self.planning_collectors:
                state = self.states_by_env[collector.env_id]
                collector.planned_candidates = planning_result.planned_by_env.get(
                    collector.env_id, []
                )
                collector.selected = _grasp_commit_queue_task(collector)
                if collector.selected is not None:
                    planned_count += 1
                    state.phase = READY_EXECUTE
                else:
                    _route_reset(state, "found no executable pregrasp plan; reset")
            print(
                f"[a2d-curobo-inprocess] planning_batch envs={len(self.planning_collectors)} planned={planned_count} ik_s={planning_result.ik_s:.3f} trajopt_s={planning_result.trajopt_s:.3f} worker_total_s={planning_result.worker_total_s:.3f} ipc_roundtrip_s={roundtrip_s - planning_result.worker_total_s:.3f}"
            )
            self.planning_attempts_total += len(self.planning_collectors)
            self.planned_envs_total += planned_count
            self.planning_collectors = []
        return False

    def _schedule_planning(self):
        waiting_plan = [state for state in self.states if state.phase == WAITING_PLAN]
        if (
            self.planning_future is None
            and waiting_plan
            and (
                len(waiting_plan) >= int(self.args.planning_batch_envs) or not self.sampling_futures
            )
        ):
            planning_states = waiting_plan[: int(self.args.planning_batch_envs)]
            for state in planning_states:
                state.phase = PLANNING
            self.planning_collectors = [state.collector for state in planning_states]
            self.planning_submitted_s = time.perf_counter()
            try:
                self.planning_future = self.planning_executor.submit(
                    plan_candidates, _planning_task(self.planning_collectors, self.args)
                )
            except BrokenProcessPool as exc:
                self.restart_planning_pool(exc, traceback.format_exc())
                return True
        return False

    def _schedule_sampling(self):
        if not self.sampling_futures and (
            not any((state.phase == WAITING_PLAN for state in self.states))
        ):
            ready_sample = [state for state in self.states if state.phase == READY_SAMPLE][
                : int(self.args.planning_batch_envs)
            ]
            sampling_submit_failed = False
            for state in ready_sample:
                task = _sampling_task(state)
                try:
                    _submit_sampling(state, self.sampling_executor, self.sampling_futures, task)
                except BrokenProcessPool as exc:
                    self.restart_sampling_pool(exc, traceback.format_exc(), [(state, task, 0)])
                    sampling_submit_failed = True
                    break
            if sampling_submit_failed:
                return True
        return False

    def _start_executions(self):
        available_slots = (
            self.target_episodes - self.success_total - _active_control_count(self.states)
        )
        if available_slots > 0:
            ready_execute = [state for state in self.states if state.phase == READY_EXECUTE][
                :available_slots
            ]
            for state in ready_execute:
                control = start_execute(
                    state.collector,
                    action_trace_stride=self.action_trace_stride,
                    pose_request_ticks=self.pose_request_ticks,
                )
                state.control = control
                state.phase = EXECUTING
                if control.failed:
                    _route_reset(state, control.failure_reason)

    def _advance_physics(self):
        reset_states = [state for state in self.states if state.phase == RESET_PENDING]
        _begin_reset(self.base_env, reset_states)
        commands = {
            state.collector.env_id: command
            for state in self.states
            if (command := _prepare_control_command(state)) is not None
        }
        settling_active = any((state.phase == SETTLING for state in self.states))
        if not commands and (not settling_active):
            pending = list(self.sampling_futures)
            if self.planning_future is not None:
                pending.append(self.planning_future)
            pending.extend(self.save_futures)
            if pending:
                wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                if self.render_gui:
                    self.base_env.sim.render()
            return None
        joint_env_ids = sorted(
            (env_id for env_id, command in commands.items() if command.action is not None)
        )
        if joint_env_ids:
            self.base_env.set_actions(
                np.stack([commands[env_id].action for env_id in joint_env_ids]),
                joint_env_ids,
            )
        pose_requests = {
            env_id: (command.wrist_pose_world, command.hand_qpos6)
            for env_id, command in commands.items()
            if command.wrist_pose_world is not None
        }
        if pose_requests:
            self.base_env.set_grasp_targets(pose_requests)
        observe_env_ids = sorted(
            (env_id for env_id, command in commands.items() if command.observe_after_tick)
        )
        record_cameras = bool(self.args.record_cameras)
        render_cameras = bool(observe_env_ids and record_cameras)
        render_viewport = bool(self.render_gui and self.tick_count % self.pose_request_ticks == 0)
        self.base_env.physics_tick(render_cameras=render_cameras, render_viewport=render_viewport)
        self.tick_count += 1
        self.status_tick_count += 1
        observations = (
            self.base_env.observations(
                observe_env_ids,
                camera_mode=self.args.camera_mode if record_cameras else None,
            )
            if observe_env_ids
            else {}
        )
        for observation in observations.values():
            observation["collection_physics_tick_id"] = np.asarray(
                [self.tick_count], dtype=np.int64
            )
        return (commands, observations)

    def _settle_envs(self):
        settled_states = []
        for state in self.states:
            if state.phase != SETTLING:
                continue
            state.settle_left -= 1
            if state.settle_left == 0:
                settled_states.append(state)
        if settled_states:
            settled_env_ids = [state.collector.env_id for state in settled_states]
            settled_observations = self.base_env.observations(settled_env_ids, camera_mode=None)
            object_poses = self.base_env.object_poses(settled_env_ids)
            if self.static_gt_data is None:
                first_env_id = settled_env_ids[0]
                self.static_gt_data = self.base_env.gt_data(env_id=first_env_id)
                self.shared_hand_resources = _build_shared_hand_resources(
                    self.static_gt_data, include_solver=False
                )
                sync_joint_value_limits_from_observation(settled_observations[first_env_id])
                self.planning_executor = _make_planning_executor(
                    None if self.log_level == "debug" else str(self.log_path)
                )
                object_name = select_object_name(
                    self.static_gt_data, str(self.args.object_name) or None
                )
                normalized_hand_gt = normalize_hand_gt_data(self.static_gt_data)
                os.environ["OPENBLAS_NUM_THREADS"] = "1"
                os.environ["OMP_NUM_THREADS"] = "1"
                os.environ["MKL_NUM_THREADS"] = "1"
                self.sampling_initargs = (
                    {field: normalized_hand_gt[field] for field in HAND_GT_FIELDS},
                    np.asarray(self.static_gt_data["vertices"][object_name], dtype=np.float64),
                    np.asarray(self.static_gt_data["faces"][object_name], dtype=np.int32),
                    None if self.log_level == "debug" else str(self.log_path),
                )
                self.sampling_executor = _make_sampling_executor(
                    int(self.args.sampling_processes), self.sampling_initargs
                )
                _console(
                    f"[datagen] Ready after {format_duration(time.perf_counter() - self.started_s)}; collecting with cuRobo planner process + {int(self.args.sampling_processes)} sampling workers"
                )
                self.progress = CollectionProgress(
                    log_level=self.log_level,
                    status_every_s=self.status_every_s,
                    tensorboard_dir=self.tensorboard_dir,
                    terminal=terminal_out(),
                )
            for state in settled_states:
                collector = state.collector
                collector.reset_observation = settled_observations[collector.env_id]
                try:
                    _build_scene(
                        state,
                        self.static_gt_data,
                        self.shared_hand_resources,
                        object_poses[collector.env_id],
                    )
                except RuntimeError as exc:
                    _route_reset(state, f"invalid scene after settle: {exc}")
                    continue
                state.phase = READY_SAMPLE

    def _finish_controls(self, commands, observations):
        finished_lifts: list[InprocessEnvState] = []
        for env_id, command in commands.items():
            state = self.states_by_env[env_id]
            if _finish_control_command(
                state,
                command,
                observations.get(env_id),
                action_trace_stride=self.action_trace_stride,
                pose_request_ticks=self.pose_request_ticks,
            ):
                finished_lifts.append(state)
        if finished_lifts:
            lift_env_ids = [state.collector.env_id for state in finished_lifts]
            object_poses = self.base_env.object_poses(lift_env_ids)
            for state in finished_lifts:
                collector = state.collector
                episode = collector.active_episode
                object_pose_after = object_poses[collector.env_id]
                lift_height_m = float(object_pose_after[2] - episode.object_pose_before_execute[2])
                if lift_height_m >= float(SUCCESS_LIFT_HEIGHT_M):
                    job = detach_successful_episode(state.collector, object_pose_after)
                    self.save_futures[self.save_executor.submit(write_save_job, job)] = job
                    self.success_total += 1
                    print(
                        f"[a2d-curobo-inprocess] env {collector.env_id} success lift={lift_height_m:.4f}m total={self.success_total}/{self.target_episodes}"
                    )
                    state.control = None
                    state.phase = (
                        RESET_PENDING if self.success_total < self.target_episodes else IDLE
                    )
                else:
                    lift = state.control
                    reason = (
                        lift.failure_reason or f"lift below success threshold: {lift_height_m:.4f}m"
                    )
                    _route_reset(state, reason)

    def _report_progress(self):
        now_s = time.perf_counter()
        if now_s - self.last_status_s >= 10.0:
            elapsed = now_s - self.last_status_s
            phase_counts = {
                phase: sum((state.phase == phase for state in self.states))
                for phase in (
                    SETTLING,
                    READY_SAMPLE,
                    SAMPLING,
                    WAITING_PLAN,
                    PLANNING,
                    READY_EXECUTE,
                    EXECUTING,
                    CLOSING,
                    LIFTING,
                )
            }
            total_elapsed = max(1e-06, now_s - self.started_s)
            print(
                f"[a2d-curobo-inprocess] status saved={self.saved_total}/{self.target_episodes} successful={self.success_total}/{self.target_episodes} saved_per_min={60.0 * self.saved_total / total_elapsed:.3f} ticks_per_s={self.status_tick_count / elapsed:.2f} saving={len(self.save_futures)} phases={phase_counts}"
            )
            self.last_status_s = now_s
            self.status_tick_count = 0
        if self.progress is not None and now_s - self.last_view_s >= 0.5:
            self.progress.update(self.snapshot())
            self.last_view_s = now_s

    def run(self):
        try:
            while not self.stop_requested:
                if self._drain_and_check_limits():
                    break
                if self._poll_sampling():
                    continue
                if self._poll_planning():
                    continue
                if self._schedule_planning():
                    continue
                if self._schedule_sampling():
                    continue
                self._start_executions()
                tick = self._advance_physics()
                if tick is None:
                    continue
                self._settle_envs()
                self._finish_controls(*tick)
                self._report_progress()
        except BaseException:
            self.aborted = True
            raise
        finally:
            final_lines: list[str] = []
            try:
                if self.progress is not None:
                    final_lines = self.progress.close(self.snapshot())
            finally:
                force_shutdown = self.stop_requested or self.stop_reason is not None or self.aborted
                _shutdown_process_pool(self.planning_executor, force=force_shutdown)
                _shutdown_process_pool(self.sampling_executor, force=force_shutdown)
                self.save_executor.shutdown(wait=True, cancel_futures=force_shutdown)
                signal.signal(signal.SIGINT, self.old_sigint)
                signal.signal(signal.SIGTERM, self.old_sigterm)
        if self.stop_requested or self.stop_reason is not None:
            reason = self.stop_reason or "external stop requested"
            _console(
                f"[datagen] Collection stopped cleanly ({reason}); saved {self.saved_total}/{self.target_episodes} trajectories.",
                force=True,
            )
            return
        elapsed_s = max(1e-06, time.perf_counter() - self.started_s)
        print(
            f"[a2d-curobo-inprocess] collection complete saved={self.saved_total} target={self.target_episodes} saved_per_min={60.0 * self.saved_total / elapsed_s:.3f} ticks={self.tick_count} ticks_per_s={self.tick_count / elapsed_s:.2f}"
        )
        for line in final_lines:
            _console(line, force=True)
        _console(f"[datagen] Data saved to: {self.output_root}", force=True)


def run_collection(base_env: Any, args: argparse.Namespace, *, render_gui: bool) -> None:
    """Own one collection run and its independently progressing environments."""
    _CollectionRunner(base_env, args, render_gui).run()
