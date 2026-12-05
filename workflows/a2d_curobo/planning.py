from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

from workflows.a2d_curobo.geometry import (
    _pose_error,
    _world_pose_to_robot_root,
    _robot_root_pose_to_world,
)

import workflows.a2d_curobo.config as a2d_config
from dexgrasplab.kinematics.robot_config import (
    RIGHT_ARM_IK,
    HAND_SOLVER_PREFIX as HAND_SOLVER_JOINT_PREFIX,
    A2D_HAND_PREFIX as HAND_LOCKED_JOINT_PREFIX,
)
from workflows.a2d_curobo.scene import _object_bbox_world, _robot_root_pose_world
from workflows.a2d_curobo.kinematics import (
    ARM2_JOINT_NAMES,
    JOINT_VALUE_LIMITS_RAD,
    seed_joint_values_from_observation,
)


DEFAULT_CUROBO_SEEDS = 32
PREGRASP_BRANCH_POST_IK_TOP_K = 64
PREGRASP_BRANCH_PLAN_TOP_K = 8
PREGRASP_BRANCH_PLAN_CHUNK_SIZE = 4
PREGRASP_BRANCH_PLAN_TIMEOUT_S = 1.0
PREGRASP_BRANCH_PLAN_ATTEMPTS = 6
PREGRASP_OBJECT_BBOX_BUFFER_M = 0.015
PREGRASP_MAX_BRANCH_EXCURSION_RAD = 1.50
PREGRASP_MAX_TRAJECTORY_COST_RAD = 3.00
EXECUTABLE_PREGRASP_PLAN_MODES = frozenset(("batch_nearest_ik_js",))
PLAN_SCORE_POS_BUCKET_M = 0.005
PLAN_SCORE_ROT_BUCKET_RAD = float(np.deg2rad(10.0))
PREGRASP_CANONICAL_THUMB_ABD_RAD = float(np.deg2rad(101.0))
PREGRASP_CANONICAL_HAND_QUANTIZATION_RAD = 0.05


@dataclass(frozen=True)
class PlannedCandidate:
    index: int
    candidate: Any
    pregrasp_plan: Any
    grasp_plan: Any | None = None


@dataclass(frozen=True)
class _PregraspPlanEntry:
    env_id: int
    candidate_index: int
    candidate: Any
    seed: Mapping[str, float]
    preferred_goal_qpos7: np.ndarray | None
    planning_pose_world: np.ndarray | None = None
    robot_root_pose_world: np.ndarray | None = None
    ik_goal_joint_values: np.ndarray | None = None


def _plan_result_to_world(
    plan: Any, target_pose_world: np.ndarray, robot_root_pose_world: np.ndarray | None
) -> Any:
    final_pose_world = _robot_root_pose_to_world(
        np.asarray(plan.final_pose_world, dtype=np.float64), robot_root_pose_world
    )
    pos_err_m, rot_err_rad = _pose_error(final_pose_world, target_pose_world)
    return replace(
        plan,
        final_pose_world=final_pose_world,
        pos_err_m=float(pos_err_m),
        rot_err_rad=float(rot_err_rad),
    )


def _solver_hand_joint_to_locked_joint(joint_name: str) -> str:
    name = str(joint_name)
    if name.startswith(HAND_SOLVER_JOINT_PREFIX):
        return f"{HAND_LOCKED_JOINT_PREFIX}{name[len(HAND_SOLVER_JOINT_PREFIX):]}"
    return name


def _canonical_pregrasp_locked_hand_value(joint_name: str, joint_value: float) -> float:
    if str(joint_name) == f"{HAND_LOCKED_JOINT_PREFIX}1_1":
        return PREGRASP_CANONICAL_THUMB_ABD_RAD
    value = float(joint_value)
    quantum = float(PREGRASP_CANONICAL_HAND_QUANTIZATION_RAD)
    if quantum > 0.0:
        value = round(value / quantum) * quantum
    return float(value)


def _seed_with_hand_qpos6(
    seed: Mapping[str, float],
    joint_order: list[str],
    hand_qpos6: np.ndarray,
) -> dict[str, float]:
    values = dict(seed)
    hand = np.asarray(hand_qpos6, dtype=np.float64).reshape(-1)
    for joint_name, joint_value in zip(joint_order[:6], hand[:6]):
        solver_joint_name = str(joint_name)
        locked_joint_name = _solver_hand_joint_to_locked_joint(solver_joint_name)
        values[solver_joint_name] = float(joint_value)
        values[locked_joint_name] = _canonical_pregrasp_locked_hand_value(
            locked_joint_name,
            float(joint_value),
        )
    return values


def _canonical_pregrasp_hand_qpos6(joint_order: list[str]) -> np.ndarray:
    hand = np.zeros(6, dtype=np.float64)
    thumb_locked_name = f"{HAND_LOCKED_JOINT_PREFIX}1_1"
    for index, joint_name in enumerate(joint_order[:6]):
        if _solver_hand_joint_to_locked_joint(str(joint_name)) == thumb_locked_name:
            hand[index] = PREGRASP_CANONICAL_THUMB_ABD_RAD
    return hand.astype(np.float32)


def _pregrasp_planning_seed(seed: Mapping[str, float], joint_order: list[str]) -> dict[str, float]:
    return _seed_with_hand_qpos6(seed, joint_order, _canonical_pregrasp_hand_qpos6(joint_order))


def _trajectory_cost(plan: Any) -> float:
    trajectory = np.asarray(plan.trajectory, dtype=np.float64).reshape(-1, len(ARM2_JOINT_NAMES))
    if trajectory.shape[0] < 2:
        if str(getattr(plan, "mode", "")) == "runtime_replan_pending":
            return 0.0
        return float("inf")
    return float(np.sum(np.linalg.norm(np.diff(trajectory, axis=0), axis=1)))


def _trajectory_rows(plan: Any) -> np.ndarray:
    return np.asarray(getattr(plan, "trajectory", []), dtype=np.float64).reshape(
        -1, len(ARM2_JOINT_NAMES)
    )


def _plan_path_metrics(plan: Any) -> tuple[float, float]:
    trajectory = _trajectory_rows(plan)
    if trajectory.shape[0] < 2:
        return float("inf"), float("inf")
    start_q = np.asarray(getattr(plan, "start_joint_values", []), dtype=np.float64).reshape(-1)
    if start_q.size < len(ARM2_JOINT_NAMES):
        start_q = trajectory[0].copy()
    relative = np.abs(trajectory - start_q[: len(ARM2_JOINT_NAMES)].reshape(1, -1))
    max_excursion = float(np.max(relative))
    path_cost = float(np.sum(np.linalg.norm(np.diff(trajectory, axis=0), axis=1)))
    return max_excursion, path_cost


def _pregrasp_plan_warning_reason(plan: Any) -> str | None:
    if not bool(getattr(plan, "success", False)) or _trajectory_rows(plan).shape[0] < 2:
        return None
    max_excursion, path_cost = _plan_path_metrics(plan)
    detail = _plan_detour_diagnostics(plan)
    detail_text = (
        f" joint={detail['joint']} start={detail['start']:.3f}"
        f" end={detail['end']:.3f} endpoint_delta={detail['endpoint_delta']:.3f}"
        f" overshoot={detail['overshoot']:.3f} backtrack={detail['backtrack']:.3f}"
    )
    if max_excursion > float(PREGRASP_MAX_BRANCH_EXCURSION_RAD):
        return (
            "BRANCH_PATH_WARN:"
            f"max_excursion={max_excursion:.3f}>"
            f"{float(PREGRASP_MAX_BRANCH_EXCURSION_RAD):.3f}{detail_text}"
        )
    if path_cost > float(PREGRASP_MAX_TRAJECTORY_COST_RAD):
        return (
            "BRANCH_PATH_WARN:"
            f"path_cost={path_cost:.3f}>"
            f"{float(PREGRASP_MAX_TRAJECTORY_COST_RAD):.3f}{detail_text}"
        )
    return None


def _plan_detour_diagnostics(plan: Any) -> dict[str, Any]:
    """Separate endpoint travel from overshoot and joint direction reversals."""
    trajectory = _trajectory_rows(plan)
    start = np.asarray(getattr(plan, "start_joint_values", []), dtype=np.float64).reshape(-1)
    if start.size < len(ARM2_JOINT_NAMES):
        start = trajectory[0]
    start = start[: len(ARM2_JOINT_NAMES)]
    path = np.vstack((start, trajectory))
    excursion = np.max(np.abs(path - start), axis=0)
    endpoint_delta = np.abs(path[-1] - start)
    lower = np.minimum(start, path[-1])
    upper = np.maximum(start, path[-1])
    overshoot = np.maximum(lower - path, path - upper).clip(min=0).max(axis=0)
    backtrack = (np.abs(np.diff(path, axis=0)).sum(axis=0) - endpoint_delta).clip(min=0)
    joint = int(np.argmax(excursion))
    return dict(
        joint=ARM2_JOINT_NAMES[joint],
        start=float(start[joint]),
        end=float(path[-1, joint]),
        endpoint_delta=float(endpoint_delta[joint]),
        overshoot=float(overshoot.max()),
        backtrack=float(backtrack.max()),
    )


def pregrasp_plan_reject_reason(plan: Any) -> str | None:
    if not bool(getattr(plan, "success", False)):
        return f"PLAN_UNSUCCESSFUL:{getattr(plan, 'status', '')}"
    if _trajectory_rows(plan).shape[0] < 2:
        return "NO_TRAJECTORY"
    mode = str(getattr(plan, "mode", ""))
    if mode not in EXECUTABLE_PREGRASP_PLAN_MODES:
        return f"MODE_REJECT:{mode or 'unknown'}"
    warning = _pregrasp_plan_warning_reason(plan)
    if warning is not None:
        return warning.replace("BRANCH_PATH_WARN", "BRANCH_PATH_REJECT", 1)
    return None


def _format_counts(counts: Mapping[str, int], limit: int = 8) -> str:
    if not counts:
        return "{}"
    items = sorted(
        ((str(name), int(count)) for name, count in counts.items()),
        key=lambda item: (-item[1], item[0]),
    )
    body = ", ".join(f"{name}:{count}" for name, count in items[: int(limit)])
    if len(items) > int(limit):
        body += f", ...(+{len(items) - int(limit)})"
    return "{" + body + "}"


def _format_distribution(
    values: list[float] | tuple[float, ...], *, scale: float = 1.0, precision: int = 4
) -> str:
    array = np.asarray([float(value) for value in values], dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)] * float(scale)
    if array.size == 0:
        return "n=0"
    fmt = f"{{:.{int(precision)}f}}"
    return (
        f"n={array.size} "
        f"min={fmt.format(float(np.min(array)))} "
        f"med={fmt.format(float(np.median(array)))} "
        f"p90={fmt.format(float(np.quantile(array, 0.90)))} "
        f"max={fmt.format(float(np.max(array)))}"
    )


def _print_plan_diagnostics(label: str, plans: list[Any]) -> None:
    if not plans:
        print(f"[a2d-curobo-test] {label} diagnostics count=0")
        return
    success_count = sum(bool(getattr(plan, "success", False)) for plan in plans)
    with_paths = sum(_trajectory_rows(plan).shape[0] > 0 for plan in plans)
    statuses = Counter(str(getattr(plan, "status", "")) or "OK" for plan in plans)
    modes = Counter(str(getattr(plan, "mode", "")) or "unknown" for plan in plans)
    pose_tol_fail = sum(
        str(getattr(plan, "status", "")).startswith("POSE_TOL_FAIL") for plan in plans
    )
    print(
        f"[a2d-curobo-test] {label} diagnostics "
        f"count={len(plans)} success={success_count}/{len(plans)} "
        f"with_paths={with_paths}/{len(plans)} pose_tol_fail={pose_tol_fail} "
        f"status_counts={_format_counts(statuses)} mode_counts={_format_counts(modes)}"
    )
    print(
        f"  pose_error pos_m={_format_distribution([getattr(plan, 'pos_err_m', float('nan')) for plan in plans])} "
        f"rot_deg={_format_distribution([getattr(plan, 'rot_err_rad', float('nan')) for plan in plans], scale=180.0 / np.pi, precision=2)}"
    )
    print(
        f"  selected_goal_error "
        f"pos_m={_format_distribution([getattr(plan, 'selected_goal_pos_err_m', float('nan')) for plan in plans])} "
        f"rot_deg={_format_distribution([getattr(plan, 'selected_goal_rot_err_rad', float('nan')) for plan in plans], scale=180.0 / np.pi, precision=2)}"
    )
    path_metrics = [_plan_path_metrics(plan) for plan in plans]
    print(
        f"  trajectory "
        f"max_excursion_rad={_format_distribution([metric[0] for metric in path_metrics])} "
        f"path_cost_rad={_format_distribution([metric[1] for metric in path_metrics])}"
    )


def _plan_branch_excursion_cost(planned: PlannedCandidate) -> tuple[float, float]:
    pre_traj = _trajectory_rows(planned.pregrasp_plan)
    grasp_traj = (
        _trajectory_rows(planned.grasp_plan)
        if planned.grasp_plan is not None
        else np.empty((0, len(ARM2_JOINT_NAMES)))
    )
    start_q = np.asarray(
        getattr(planned.pregrasp_plan, "start_joint_values", []), dtype=np.float64
    ).reshape(-1)
    if start_q.size < len(ARM2_JOINT_NAMES):
        if pre_traj.shape[0] > 0:
            start_q = pre_traj[0].copy()
        else:
            if str(getattr(planned.pregrasp_plan, "mode", "")) == "runtime_replan_pending":
                return 0.0, 0.0
            return float("inf"), float("inf")
    rows: list[np.ndarray] = []
    if pre_traj.shape[0] > 0:
        rows.append(pre_traj)
    if grasp_traj.shape[0] > 0:
        rows.append(grasp_traj)
    if not rows:
        if str(getattr(planned.pregrasp_plan, "mode", "")) == "runtime_replan_pending":
            return 0.0, 0.0
        return float("inf"), float("inf")
    path = np.vstack(rows)
    abs_delta = np.abs(path - start_q[: len(ARM2_JOINT_NAMES)].reshape(1, -1))
    per_joint_excursion = np.max(abs_delta, axis=0)
    return float(np.max(per_joint_excursion)), float(np.sum(per_joint_excursion))


def _pending_runtime_plan(target_pose_world: np.ndarray, status: str) -> Any:
    return SimpleNamespace(
        success=True,
        arm2_joint_names=ARM2_JOINT_NAMES,
        trajectory=np.empty((0, len(ARM2_JOINT_NAMES)), dtype=np.float64),
        final_pose_world=np.asarray(target_pose_world, dtype=np.float64).reshape(7),
        pos_err_m=0.0,
        rot_err_rad=0.0,
        status=str(status),
        interpolation_dt_s=0.0,
        mode="runtime_replan_pending",
    )


def _score_bucket(value: float, bucket_size: float) -> int:
    if not np.isfinite(float(value)):
        return 10**9
    return int(np.floor(max(0.0, float(value)) / max(1e-9, float(bucket_size))))


def _select_post_ik_plan_entries(
    scored_entries: list[tuple[tuple[float, ...], _PregraspPlanEntry]],
) -> list[_PregraspPlanEntry]:
    post_ik_entries = scored_entries[: int(PREGRASP_BRANCH_POST_IK_TOP_K)]
    return [
        entry
        for _, entry in sorted(post_ik_entries, key=lambda item: item[0])[
            : int(PREGRASP_BRANCH_PLAN_TOP_K)
        ]
    ]


def _plan_score(planned: PlannedCandidate) -> tuple[float, float, float, float, float, int, int]:
    pre = planned.pregrasp_plan
    grasp = planned.grasp_plan
    grasp_pos_err = 0.0 if grasp is None else float(grasp.pos_err_m)
    grasp_rot_err = 0.0 if grasp is None else float(grasp.rot_err_rad)
    pose_error = float(pre.pos_err_m) + grasp_pos_err
    rot_error = float(pre.rot_err_rad) + grasp_rot_err
    motion_cost = _trajectory_cost(pre) + (0.0 if grasp is None else _trajectory_cost(grasp))
    branch_max_excursion, branch_sum_excursion = _plan_branch_excursion_cost(planned)
    return (
        branch_max_excursion,
        branch_sum_excursion,
        motion_cost,
        1.0 - float(planned.candidate.approach_downward_dot),
        -float(planned.candidate.quality_score),
        _score_bucket(pose_error, PLAN_SCORE_POS_BUCKET_M),
        _score_bucket(rot_error, PLAN_SCORE_ROT_BUCKET_RAD),
    )


def _actual_arm2_qpos7(observation: dict[str, np.ndarray]) -> np.ndarray:
    arms = np.asarray(observation.get("arm_joints_states", []), dtype=np.float32).reshape(-1)
    if arms.size >= 14:
        return arms[-7:].copy()
    return np.asarray([], dtype=np.float32)


def _make_solver(*, use_motion_gen_cuda_graph: bool = True) -> Any:
    """Select arm model inputs; pregrasp acceptance is applied by the caller."""
    from dexgrasplab.kinematics.curobo_motion_planning import (
        CuroboArm2HandRootIKSolver,
    )

    robot_config = RIGHT_ARM_IK
    arm2_limits = {
        joint_name: JOINT_VALUE_LIMITS_RAD[joint_name]
        for joint_name in robot_config["arm2_joint_names"]
        if joint_name in JOINT_VALUE_LIMITS_RAD
    }
    solver = CuroboArm2HandRootIKSolver(
        num_seeds=DEFAULT_CUROBO_SEEDS,
        position_threshold_m=a2d_config.EXECUTE_WRIST_POS_TOL_M,
        rotation_threshold_rad=a2d_config.EXECUTE_WRIST_ROT_TOL_RAD,
        joint_limits_by_name=arm2_limits,
        use_motion_gen_cuda_graph=use_motion_gen_cuda_graph,
        **robot_config,
    )
    return solver


def _select_pregrasp_candidates_multi_env(
    solver: Any,
    states: list[Any],
    *,
    pregrasp_pose_policy: Any,
    fast_pregrasp_planning: bool = False,
) -> dict[int, list[PlannedCandidate]]:
    if not states:
        return {}
    first_scene = states[0].scene
    if first_scene is None:
        raise RuntimeError("multi-env pregrasp planning called without scene")

    planned_by_env: dict[int, list[PlannedCandidate]] = {int(state.env_id): [] for state in states}
    attempted_by_env: dict[int, int] = {int(state.env_id): 0 for state in states}
    all_planned_by_env: dict[int, list[PlannedCandidate]] = {
        int(state.env_id): [] for state in states
    }
    use_local_batch_frame = len(states) > 1
    solve_pregrasp_orientation = bool(a2d_config.PREGRASP_SOLVE_ORIENTATION)

    candidate_items_by_env: dict[int, list[tuple[int, Any]]] = {}
    entry_context_by_env: dict[
        int, tuple[Mapping[str, float], np.ndarray | None, np.ndarray | None]
    ] = {}
    for state in states:
        if state.scene is None:
            raise RuntimeError("multi-env pregrasp planning called without scene")
        base_seed = seed_joint_values_from_observation(state.scene.observation)
        current_qpos7 = _actual_arm2_qpos7(state.scene.observation)
        robot_root_pose_world = _robot_root_pose_world(state.scene.observation)
        preferred_goal_qpos7 = (
            current_qpos7[: len(ARM2_JOINT_NAMES)].copy()
            if current_qpos7.size >= len(ARM2_JOINT_NAMES)
            else None
        )
        env_id = int(state.env_id)
        entry_context_by_env[env_id] = (
            _pregrasp_planning_seed(base_seed, state.scene.joint_order),
            preferred_goal_qpos7,
            robot_root_pose_world,
        )
        candidate_items_by_env[env_id] = list(enumerate(state.sampled_candidates or []))
    active_env_ids = [env_id for env_id, items in candidate_items_by_env.items() if items]
    if not active_env_ids:
        return planned_by_env

    probe_entries: list[_PregraspPlanEntry] = []
    for state in states:
        env_id = int(state.env_id)
        seed, preferred_goal_qpos7, robot_root_pose_world = entry_context_by_env[env_id]
        for index, candidate in candidate_items_by_env[env_id]:
            target_pose_world = np.asarray(candidate.pregrasp_pose_world, dtype=np.float64).reshape(
                7
            )
            probe_entries.append(
                _PregraspPlanEntry(
                    env_id=env_id,
                    candidate_index=int(index),
                    candidate=candidate,
                    seed=seed,
                    preferred_goal_qpos7=preferred_goal_qpos7,
                    planning_pose_world=(
                        _world_pose_to_robot_root(target_pose_world, robot_root_pose_world)
                        if use_local_batch_frame
                        else target_pose_world
                    ),
                    robot_root_pose_world=robot_root_pose_world,
                )
            )

    ik_probe_results = solver.probe_batch_ik_goals(
        hand_root_poses_world=[
            (
                entry.planning_pose_world
                if entry.planning_pose_world is not None
                else entry.candidate.pregrasp_pose_world
            )
            for entry in probe_entries
        ],
        seed_joint_values_by_name=[entry.seed for entry in probe_entries],
        robot_root_pose_world=(
            None if use_local_batch_frame else _robot_root_pose_world(first_scene.observation)
        ),
        solve_orientation=solve_pregrasp_orientation,
        orientation_task_weight=(
            a2d_config.PREGRASP_ORIENTATION_WEIGHT if solve_pregrasp_orientation else None
        ),
        table_height_world=first_scene.table_height_world,
        object_bbox_world=None if use_local_batch_frame else _object_bbox_world(first_scene),
        object_bbox_buffer_m=PREGRASP_OBJECT_BBOX_BUFFER_M,
        preferred_goal_qpos7_by_index=[entry.preferred_goal_qpos7 for entry in probe_entries],
        goal_pos_tolerance_m=pregrasp_pose_policy.pos_tol_m,
        goal_rot_tolerance_rad=(
            pregrasp_pose_policy.rot_tol_rad if solve_pregrasp_orientation else float(np.pi)
        ),
        prefer_current_branch=True,
        log_selection=False,
    )

    scored_probe_entries_by_env: dict[int, list[tuple[tuple[float, ...], _PregraspPlanEntry]]] = {
        int(state.env_id): [] for state in states
    }
    ik_success_by_env: dict[int, int] = {int(state.env_id): 0 for state in states}
    for entry, probe_result in zip(probe_entries, ik_probe_results):
        if not bool(getattr(probe_result, "success", False)):
            continue
        if fast_pregrasp_planning:
            entry = replace(entry, ik_goal_joint_values=probe_result.ranked_goal_joint_values)
        ik_success_by_env[int(entry.env_id)] += 1
        selected_goal = np.asarray(
            probe_result.selected_goal_joint_values, dtype=np.float64
        ).reshape(-1)
        preferred = np.asarray(entry.preferred_goal_qpos7, dtype=np.float64).reshape(-1)
        if selected_goal.size >= len(ARM2_JOINT_NAMES) and preferred.size >= len(ARM2_JOINT_NAMES):
            delta = np.abs(
                selected_goal[: len(ARM2_JOINT_NAMES)] - preferred[: len(ARM2_JOINT_NAMES)]
            )
            max_delta = float(np.max(delta))
            sum_delta = float(np.sum(delta))
        else:
            max_delta = float("inf")
            sum_delta = float("inf")
        scored_probe_entries_by_env[int(entry.env_id)].append(
            (
                (
                    max_delta,
                    sum_delta,
                    float(probe_result.selected_goal_pos_err_m),
                    float(probe_result.selected_goal_rot_err_rad),
                    1.0 - float(entry.candidate.approach_downward_dot),
                    -float(entry.candidate.quality_score),
                    int(entry.candidate_index),
                ),
                entry,
            )
        )

    selected_entries_by_env: dict[int, list[_PregraspPlanEntry]] = {
        env_id: _select_post_ik_plan_entries(scored_entries)
        for env_id, scored_entries in scored_probe_entries_by_env.items()
    }
    total_ik_success = sum(int(value) for value in ik_success_by_env.values())
    print(
        f"[a2d-curobo-test] multi-env pregrasp branch IK prefilter "
        f"envs={len(states)} candidates={len(probe_entries)} "
        f"ik_success={total_ik_success}/{len(probe_entries)} "
        f"selected_for_plan={sum(len(entries) for entries in selected_entries_by_env.values())}"
    )
    for state in states:
        env_id = int(state.env_id)
        print(
            f"[a2d-curobo-test] env {env_id} pregrasp branch IK prefilter "
            f"candidates={len(candidate_items_by_env[env_id])} "
            f"ik_success={ik_success_by_env[env_id]} "
            f"selected_for_plan={len(selected_entries_by_env[env_id])}"
        )
    active_plan_env_ids = [env_id for env_id, entries in selected_entries_by_env.items() if entries]

    def _run_branch_batch(batch_entries: list[_PregraspPlanEntry]) -> None:
        if not batch_entries:
            return
        pregrasp_batch_plans = solver.plan_batch_via_nearest_ik_goals(
            hand_root_poses_world=[
                (
                    entry.planning_pose_world
                    if entry.planning_pose_world is not None
                    else entry.candidate.pregrasp_pose_world
                )
                for entry in batch_entries
            ],
            seed_joint_values_by_name=[entry.seed for entry in batch_entries],
            robot_root_pose_world=(
                None if use_local_batch_frame else _robot_root_pose_world(first_scene.observation)
            ),
            solve_orientation=solve_pregrasp_orientation,
            orientation_task_weight=(
                a2d_config.PREGRASP_ORIENTATION_WEIGHT if solve_pregrasp_orientation else None
            ),
            timeout_s=float(PREGRASP_BRANCH_PLAN_TIMEOUT_S),
            max_attempts=int(PREGRASP_BRANCH_PLAN_ATTEMPTS),
            table_height_world=first_scene.table_height_world,
            object_bbox_world=None if use_local_batch_frame else _object_bbox_world(first_scene),
            object_bbox_buffer_m=PREGRASP_OBJECT_BBOX_BUFFER_M,
            preferred_goal_qpos7_by_index=[entry.preferred_goal_qpos7 for entry in batch_entries],
            goal_pos_tolerance_m=pregrasp_pose_policy.pos_tol_m,
            goal_rot_tolerance_rad=(
                pregrasp_pose_policy.rot_tol_rad if solve_pregrasp_orientation else float(np.pi)
            ),
            prefer_current_branch=True,
            precomputed_ik_goals_by_index=(
                [entry.ik_goal_joint_values for entry in batch_entries]
                if fast_pregrasp_planning
                else None
            ),
            stop_on_first_acceptable_plan=fast_pregrasp_planning,
            max_path_excursion_rad=(
                PREGRASP_MAX_BRANCH_EXCURSION_RAD if fast_pregrasp_planning else None
            ),
            max_path_length_rad=(
                PREGRASP_MAX_TRAJECTORY_COST_RAD if fast_pregrasp_planning else None
            ),
        )

        for entry, pregrasp_plan in zip(batch_entries, pregrasp_batch_plans):
            if use_local_batch_frame:
                pregrasp_plan = _plan_result_to_world(
                    pregrasp_plan,
                    np.asarray(entry.candidate.pregrasp_pose_world, dtype=np.float64).reshape(7),
                    entry.robot_root_pose_world,
                )
            planned = PlannedCandidate(
                index=int(entry.candidate_index),
                candidate=entry.candidate,
                pregrasp_plan=pregrasp_plan,
            )
            all_planned_by_env[int(entry.env_id)].append(planned)
            reject_reason = pregrasp_plan_reject_reason(pregrasp_plan)
            if reject_reason is not None:
                print(
                    f"[a2d-curobo-test] env {entry.env_id} pregrasp branch batch rejected "
                    f"candidate={entry.candidate_index} reason={reject_reason} "
                    f"status={getattr(pregrasp_plan, 'status', '')}"
                )
                continue
            planned_by_env[int(entry.env_id)].append(planned)

    chunk_size = max(1, int(PREGRASP_BRANCH_PLAN_CHUNK_SIZE))
    for offset in range(0, int(PREGRASP_BRANCH_PLAN_TOP_K), chunk_size):
        entries = []
        for state in states:
            env_id = int(state.env_id)
            if planned_by_env[env_id]:
                continue
            for entry in selected_entries_by_env[env_id][offset : offset + chunk_size]:
                entries.append(entry)
                attempted_by_env[env_id] += 1
        if not entries:
            continue
        _run_branch_batch(entries)
        if all(planned_by_env[env_id] for env_id in active_plan_env_ids):
            break

    total_success = sum(
        bool(item.pregrasp_plan.success) for planned in planned_by_env.values() for item in planned
    )
    total_attempted = sum(int(value) for value in attempted_by_env.values())
    all_pregrasp_plans = [
        item.pregrasp_plan for planned in all_planned_by_env.values() for item in planned
    ]
    _print_plan_diagnostics("multi-env pregrasp branch batch", all_pregrasp_plans)
    print(
        f"[a2d-curobo-test] multi-env pregrasp branch batch "
        f"envs={len(states)} candidates={total_attempted} successful={total_success}/{total_attempted}"
    )
    for state in states:
        env_id = int(state.env_id)
        planned = planned_by_env[env_id]
        attempted = int(attempted_by_env[env_id])
        _print_plan_diagnostics(
            f"env {state.env_id} pregrasp branch batch",
            [item.pregrasp_plan for item in all_planned_by_env[env_id]],
        )
        print(
            f"[a2d-curobo-test] env {state.env_id} executable pregrasp branch plans: "
            f"{len(planned)}/{attempted}"
        )

    return {
        int(env_id): sorted(planned, key=_plan_score) for env_id, planned in planned_by_env.items()
    }


def _print_plan_summary(planned: list[PlannedCandidate]) -> None:
    print("[a2d-curobo-test] best candidates for runtime replan")
    _print_plan_diagnostics(
        "runtime pregrasp candidate pool",
        [item.pregrasp_plan for item in planned],
    )
    for rank, item in enumerate(planned[:5], start=1):
        score = _plan_score(item)
        grasp = item.grasp_plan
        grasp_pos_err = float("nan") if grasp is None else float(grasp.pos_err_m)
        grasp_status = "runtime_replan" if grasp is None else str(grasp.status)
        print(
            f"  #{rank}: candidate={item.index} pair={item.candidate.pair_attempt} "
            f"angle={item.candidate.angle_deg:.0f} "
            f"down={item.candidate.approach_downward_dot:.3f} "
            f"motion={_trajectory_cost(item.pregrasp_plan):.3f} "
            f"quality={item.candidate.quality_score:.3f} "
            f"pre_p={item.pregrasp_plan.pos_err_m:.4f} "
            f"grasp_p={grasp_pos_err:.4f} "
            f"pre_status={item.pregrasp_plan.status} "
            f"grasp_status={grasp_status} "
            f"score={score}"
        )
