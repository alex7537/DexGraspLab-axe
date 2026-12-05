"""cuRobo joint-goal and pose-goal trajectory planning for the selected arm."""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Mapping, Sequence, cast
import numpy as np
import torch
from curobo.types.math import Pose
from curobo.types.state import JointState
from curobo.rollout.cost.pose_cost import PoseCostMetric
from curobo.rollout.rollout_base import Goal
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenPlanConfig, MotionGenStatus
from dexgrasplab.kinematics.ranked_plan_selection import (
    RankedPlanSelection,
    select_ranked_plans_in_batches,
)
from .curobo_backend import (
    ARM2_BRANCH_MAX_PATH_EXCURSION_RAD,
    ARM2_BRANCH_MAX_PATH_LENGTH_RAD,
    ARM2_IK_GOAL_PLAN_TRIALS,
    ARM2_JOINT_GOAL_BATCH_CAPACITY,
    Arm2MotionPlanResult,
    OBJECT_WORLD_BUFFER_M,
    _format_distribution,
    _print_motion_plan_batch_diagnostics,
)
from .curobo_ik_queries import CuroboIKQueries


class CuroboArm2HandRootIKSolver(CuroboIKQueries):

    def plan_batch_via_nearest_ik_goals(
        self,
        hand_root_poses_world: Sequence[Sequence[float]],
        seed_joint_values_by_name: Sequence[Mapping[str, float]],
        robot_root_pose_world: Sequence[float] | None = None,
        solve_orientation: bool = True,
        orientation_task_weight: float | None = None,
        timeout_s: float = 3.0,
        max_attempts: int = 20,
        table_height_world: float | None = None,
        object_bbox_world: Sequence[Sequence[float]] | None = None,
        object_bbox_buffer_m: float | None = OBJECT_WORLD_BUFFER_M,
        ik_return_seeds: int | None = None,
        ik_num_seeds: int | None = None,
        preferred_goal_qpos7_by_index: Sequence[Sequence[float] | None] | None = None,
        goal_pos_tolerance_m: float | None = None,
        goal_rot_tolerance_rad: float | None = None,
        prefer_current_branch: bool = False,
        precomputed_ik_goals_by_index: Sequence[np.ndarray | None] | None = None,
        stop_on_first_acceptable_plan: bool = False,
        max_path_excursion_rad: float | None = None,
        max_path_length_rad: float | None = None,
    ) -> list[Arm2MotionPlanResult]:
        target_poses_world = np.asarray(hand_root_poses_world, dtype=np.float64).reshape(-1, 7)
        seed_values = list(seed_joint_values_by_name)
        if len(seed_values) != target_poses_world.shape[0]:
            raise ValueError("Batch pose count and seed count must match.")
        if not seed_values:
            return []
        preferred_values = (
            list(preferred_goal_qpos7_by_index)
            if preferred_goal_qpos7_by_index is not None
            else [None] * len(seed_values)
        )
        if len(preferred_values) != len(seed_values):
            raise ValueError("Preferred goal count must match batch pose count.")

        cached_values = (
            None if precomputed_ik_goals_by_index is None else list(precomputed_ik_goals_by_index)
        )
        if cached_values is not None and len(cached_values) != len(seed_values):
            raise ValueError("Precomputed IK goal count must match batch pose count.")
        locked_keys = [self._locked_key(self._locked_joint_values(seed)) for seed in seed_values]
        if any(locked_key != locked_keys[0] for locked_key in locked_keys[1:]):
            grouped_indices: dict[tuple[float, ...], list[int]] = {}
            for index, locked_key in enumerate(locked_keys):
                grouped_indices.setdefault(locked_key, []).append(index)
            group_sizes = sorted(
                (len(indices) for indices in grouped_indices.values()), reverse=True
            )
            print(
                "[a2d-curobo] nearest_ik_batch locked-key split "
                f"groups={len(grouped_indices)} total={len(seed_values)} "
                f"top_group_sizes={group_sizes[:8]}"
            )
            merged_results: list[Arm2MotionPlanResult | None] = [None] * len(seed_values)
            for group_indices in grouped_indices.values():
                group_results = self.plan_batch_via_nearest_ik_goals(
                    hand_root_poses_world=[target_poses_world[index] for index in group_indices],
                    seed_joint_values_by_name=[seed_values[index] for index in group_indices],
                    robot_root_pose_world=robot_root_pose_world,
                    solve_orientation=solve_orientation,
                    orientation_task_weight=orientation_task_weight,
                    timeout_s=timeout_s,
                    max_attempts=max_attempts,
                    table_height_world=table_height_world,
                    object_bbox_world=object_bbox_world,
                    object_bbox_buffer_m=object_bbox_buffer_m,
                    ik_return_seeds=ik_return_seeds,
                    ik_num_seeds=ik_num_seeds,
                    preferred_goal_qpos7_by_index=[
                        preferred_values[index] for index in group_indices
                    ],
                    goal_pos_tolerance_m=goal_pos_tolerance_m,
                    goal_rot_tolerance_rad=goal_rot_tolerance_rad,
                    prefer_current_branch=prefer_current_branch,
                    precomputed_ik_goals_by_index=(
                        None
                        if cached_values is None
                        else [cached_values[index] for index in group_indices]
                    ),
                    stop_on_first_acceptable_plan=stop_on_first_acceptable_plan,
                    max_path_excursion_rad=max_path_excursion_rad,
                    max_path_length_rad=max_path_length_rad,
                )
                for local_index, result in enumerate(group_results):
                    merged_results[group_indices[local_index]] = result
            merged = [result for result in merged_results if result is not None]
            _print_motion_plan_batch_diagnostics(
                "nearest_ik_batch_grouped",
                merged,
                solve_orientation=bool(solve_orientation),
                world_model_enabled=table_height_world is not None or object_bbox_world is not None,
                extra=f"locked_groups={len(grouped_indices)} top_group_sizes={group_sizes[:8]}",
            )
            return merged

        locked_joint_values = self._locked_joint_values(seed_values[0])
        world_model = self._table_world_model(
            table_height_world,
            robot_root_pose_world,
            object_bbox_world,
            object_bbox_buffer_m=object_bbox_buffer_m,
        )
        motion_gen = self._motion_gen_for_locked_joints(locked_joint_values, world_model)
        ik_solver = motion_gen.ik_solver

        start_qpos = np.vstack([self._arm2_seed(seed) for seed in seed_values]).astype(np.float32)
        target_poses_root = np.vstack(
            [self._world_pose_to_root(pose, robot_root_pose_world) for pose in target_poses_world]
        ).astype(np.float32)
        start_q = torch.as_tensor(
            start_qpos, device=self.tensor_args.device, dtype=self.tensor_args.dtype
        )
        pose_cost_metric = (
            PoseCostMetric.reset_metric()
            if solve_orientation
            else self._partial_pose_metric(orientation_task_weight)
        )
        ik_solver.update_pose_cost_metric(pose_cost_metric)

        preferred_q_rows = []
        has_preferred = False
        preferred_q_tensors: list[torch.Tensor | None] = []
        for index, preferred_qpos7 in enumerate(preferred_values):
            preferred_q = None
            if preferred_qpos7 is not None:
                preferred_arr = np.asarray(preferred_qpos7, dtype=np.float32).reshape(-1)
                if preferred_arr.size >= len(self.arm2_joint_names) and np.all(
                    np.isfinite(preferred_arr[: len(self.arm2_joint_names)])
                ):
                    preferred_q = torch.as_tensor(
                        preferred_arr[: len(self.arm2_joint_names)],
                        device=self.tensor_args.device,
                        dtype=self.tensor_args.dtype,
                    )
            if preferred_q is None:
                preferred_q_rows.append(start_q[index].detach().cpu().numpy())
                preferred_q_tensors.append(None)
            else:
                preferred_q_rows.append(preferred_q.detach().cpu().numpy())
                preferred_q_tensors.append(preferred_q.reshape(-1))
                has_preferred = True

        goal = Pose(
            position=torch.as_tensor(
                target_poses_root[:, :3],
                device=self.tensor_args.device,
                dtype=self.tensor_args.dtype,
            ),
            quaternion=torch.as_tensor(
                target_poses_root[:, 3:7],
                device=self.tensor_args.device,
                dtype=self.tensor_args.dtype,
            ),
        )
        seed_rows = [start_q]
        if has_preferred:
            preferred_q_batch = torch.as_tensor(
                np.asarray(preferred_q_rows, dtype=np.float32),
                device=self.tensor_args.device,
                dtype=self.tensor_args.dtype,
            )
            seed_rows.append(preferred_q_batch)
        # cuRobo batch IK expects seed_config in (batch, n_seed_rows, dof).
        seed_config = torch.stack(seed_rows, dim=1)
        num_ik_seeds = max(1, int(self.num_seeds if ik_num_seeds is None else ik_num_seeds))
        return_ik_seeds = max(
            1,
            int(min(num_ik_seeds, 32 if ik_return_seeds is None else ik_return_seeds)),
        )

        def solve_indices(indices: list[int]) -> list[SimpleNamespace]:
            ik_solver.update_pose_cost_metric(pose_cost_metric)
            try:
                solved = ik_solver.solve_batch(
                    Pose(position=goal.position[indices], quaternion=goal.quaternion[indices]),
                    retract_config=start_q[indices],
                    seed_config=seed_config[indices],
                    return_seeds=return_ik_seeds,
                    num_seeds=num_ik_seeds,
                )
                return [
                    SimpleNamespace(solution=solved.solution[i], success=solved.success[i])
                    for i in range(len(indices))
                ]
            finally:
                ik_solver.update_pose_cost_metric(PoseCostMetric.reset_metric())

        if cached_values is None:
            ik_items = solve_indices(list(range(len(seed_values))))
        else:
            ik_items = [
                self._checked_precomputed_ik_result(value, ik_solver) for value in cached_values
            ]
            ik_solver.update_pose_cost_metric(PoseCostMetric.reset_metric())
        cache_hits = 0
        cache_fallbacks = 0

        plans: list[Arm2MotionPlanResult | None] = [None] * len(seed_values)
        q_goals_by_index: list[list[torch.Tensor]] = [[] for _ in seed_values]
        selections: dict[int, RankedPlanSelection] = {}
        q_goal_counts: list[int] = []
        for index, target_pose_world in enumerate(target_poses_world):

            def rank_item(item: SimpleNamespace, *, cached: bool) -> list[torch.Tensor]:
                return self._rank_ik_solutions(
                    item,
                    start_q[index].reshape(-1),
                    ik_solver=ik_solver,
                    target_pose_world=target_pose_world,
                    robot_root_pose_world=robot_root_pose_world,
                    solve_orientation=bool(solve_orientation),
                    pos_tolerance_m=(
                        self.position_threshold_m
                        if goal_pos_tolerance_m is None
                        else float(goal_pos_tolerance_m)
                    ),
                    rot_tolerance_rad=(
                        self.rotation_threshold_rad
                        if goal_rot_tolerance_rad is None
                        else float(goal_rot_tolerance_rad)
                    ),
                    extra_goal_qpos7=preferred_q_tensors[index],
                    prefer_current_branch=bool(prefer_current_branch),
                    append_extra_goal=not cached,
                )

            q_goals = rank_item(ik_items[index], cached=cached_values is not None)
            if cached_values is not None:
                if q_goals:
                    cache_hits += 1
                else:
                    cache_fallbacks += 1
                    q_goals = rank_item(solve_indices([index])[0], cached=False)
            q_goal_counts.append(len(q_goals))
            if not q_goals:
                final_pose_root = self._fk_pose_root(
                    ik_solver,
                    start_qpos[index],
                    link_name=self.hand_root_frame,
                )
                final_pose_world = self._root_pose_to_world(final_pose_root, robot_root_pose_world)
                pos_err_m, rot_err_rad = self._pose_error(final_pose_world, target_pose_world)
                plans[index] = Arm2MotionPlanResult(
                    success=False,
                    arm2_joint_names=self.arm2_joint_names,
                    trajectory=np.empty((0, len(self.arm2_joint_names)), dtype=np.float64),
                    final_pose_world=final_pose_world,
                    pos_err_m=float(pos_err_m),
                    rot_err_rad=float(rot_err_rad),
                    status="IK_FAIL",
                    start_joint_values=start_qpos[index].astype(np.float64),
                    mode="batch_nearest_ik_js",
                )
                continue
            q_goals_by_index[index] = q_goals
            selections[index] = RankedPlanSelection(
                start_joint_values=start_qpos[index].astype(np.float64),
                arm_dof=len(self.arm2_joint_names),
                max_goal_trials=ARM2_IK_GOAL_PLAN_TRIALS,
                prefer_current_branch=bool(prefer_current_branch),
                stop_on_first_acceptable_plan=bool(stop_on_first_acceptable_plan),
                max_path_excursion_rad=(
                    ARM2_BRANCH_MAX_PATH_EXCURSION_RAD
                    if max_path_excursion_rad is None
                    else float(max_path_excursion_rad)
                ),
                max_path_length_rad=(
                    ARM2_BRANCH_MAX_PATH_LENGTH_RAD
                    if max_path_length_rad is None
                    else float(max_path_length_rad)
                ),
            )

        def solve_wave(
            batch_indices: list[int], goals: list[torch.Tensor]
        ) -> list[Arm2MotionPlanResult]:
            return [
                replace(plan, mode="batch_nearest_ik_js")
                for plan in self._plan_joint_goal_batch(
                    motion_gen=motion_gen,
                    target_poses_world=target_poses_world[batch_indices],
                    start_qpos=start_qpos[batch_indices],
                    goal_qpos=torch.stack(goals).detach().cpu().numpy().astype(np.float32),
                    robot_root_pose_world=robot_root_pose_world,
                    timeout_s=timeout_s,
                    max_attempts=max_attempts,
                )
            ]

        selected_plans = select_ranked_plans_in_batches(
            q_goals_by_index,
            selections,
            solve_wave,
        )
        for index, plan in selected_plans.items():
            plans[index] = plan
        if cached_values is not None:
            print(
                f"[a2d-curobo] precomputed IK validated={cache_hits}/{len(seed_values)} fallback={cache_fallbacks}"
            )
        completed_plans = cast(list[Arm2MotionPlanResult], plans)
        _print_motion_plan_batch_diagnostics(
            "nearest_ik_batch",
            completed_plans,
            solve_orientation=bool(solve_orientation),
            world_model_enabled=world_model is not None,
            extra=(
                f"q_goals={_format_distribution(q_goal_counts, precision=1)} "
                f"preferred_refs={sum(value is not None for value in preferred_values)}/{len(preferred_values)}"
            ),
        )
        return completed_plans


    def _plan_joint_goal_batch(
        self,
        motion_gen: MotionGen,
        target_poses_world: np.ndarray,
        start_qpos: np.ndarray,
        goal_qpos: np.ndarray,
        robot_root_pose_world: Sequence[float] | None,
        timeout_s: float,
        max_attempts: int,
    ) -> list[Arm2MotionPlanResult]:
        query_count = int(start_qpos.shape[0])
        trajectories: list[np.ndarray | None] = [None] * query_count
        attempts_by_query = [0] * query_count
        solve_time_by_query = [0.0] * query_count
        trajopt_time_by_query = [0.0] * query_count
        status_by_query = [str(MotionGenStatus.TRAJOPT_FAIL)] * query_count
        pending = list(range(query_count))
        solve_started_s = time.perf_counter()
        num_seeds = int(motion_gen.js_trajopt_solver.num_seeds)
        plan_config = MotionGenPlanConfig()

        for attempt in range(max(1, int(max_attempts))):
            real_indices = list(pending)
            padded_indices = real_indices + [real_indices[-1]] * (
                ARM2_JOINT_GOAL_BATCH_CAPACITY - len(real_indices)
            )
            padded_start = torch.as_tensor(
                start_qpos[padded_indices],
                device=self.tensor_args.device,
                dtype=self.tensor_args.dtype,
            )
            padded_goal = torch.as_tensor(
                goal_qpos[padded_indices],
                device=self.tensor_args.device,
                dtype=self.tensor_args.dtype,
            )
            batch_goal = Goal(
                current_state=JointState.from_position(
                    padded_start,
                    joint_names=list(self.arm2_joint_names),
                ),
                goal_state=JointState.from_position(
                    padded_goal,
                    joint_names=list(self.arm2_joint_names),
                ),
            )
            raw_result = motion_gen.js_trajopt_solver.solve_batch(
                batch_goal,
                return_all_solutions=True,
                num_seeds=num_seeds,
            )
            raw_solve_time = float(raw_result.solve_time)
            raw_success = raw_result.success.reshape(
                ARM2_JOINT_GOAL_BATCH_CAPACITY,
                num_seeds,
            )
            raw_actions = raw_result.raw_action.reshape(
                ARM2_JOINT_GOAL_BATCH_CAPACITY,
                num_seeds,
                motion_gen.js_trajopt_solver.action_horizon,
                len(self.arm2_joint_names),
            )
            raw_dt = raw_result.optimized_dt.reshape(
                ARM2_JOINT_GOAL_BATCH_CAPACITY,
                num_seeds,
            )

            finetune_records: list[SimpleNamespace] = []
            for local_index, query_index in enumerate(real_indices):
                attempts_by_query[query_index] = attempt
                solve_time_by_query[query_index] += raw_solve_time
                trajopt_time_by_query[query_index] += raw_solve_time
                successful_seeds = torch.nonzero(raw_success[local_index], as_tuple=False).reshape(
                    -1
                )
                if successful_seeds.numel() == 0:
                    status_by_query[query_index] = str(MotionGenStatus.TRAJOPT_FAIL)
                    continue
                finetune_records.append(
                    SimpleNamespace(
                        query_index=query_index,
                        seed=raw_actions[
                            local_index,
                            int(successful_seeds[0].item()),
                        ].clone(),
                        optimized_dt=float(
                            raw_dt[
                                local_index,
                                int(successful_seeds[0].item()),
                            ].item()
                        ),
                    )
                )

            finetune_pending = list(finetune_records)
            for finetune_attempt in range(plan_config.finetune_attempts):
                if not finetune_pending:
                    break
                real_finetune_count = len(finetune_pending)
                padded_records = finetune_pending + [finetune_pending[-1]] * (
                    ARM2_JOINT_GOAL_BATCH_CAPACITY - real_finetune_count
                )
                finetune_start = torch.as_tensor(
                    np.vstack([start_qpos[item.query_index] for item in padded_records]),
                    device=self.tensor_args.device,
                    dtype=self.tensor_args.dtype,
                )
                finetune_goal = torch.as_tensor(
                    np.vstack([goal_qpos[item.query_index] for item in padded_records]),
                    device=self.tensor_args.device,
                    dtype=self.tensor_args.dtype,
                )
                finetune_seed = torch.stack([item.seed for item in padded_records])
                base_dt = max(float(item.optimized_dt) for item in finetune_pending)
                scaled_dt = max(
                    base_dt
                    * float(plan_config.finetune_js_dt_scale)
                    * float(plan_config.finetune_dt_decay) ** finetune_attempt,
                    float(motion_gen.finetune_js_trajopt_solver.minimum_trajectory_dt.item()),
                )
                motion_gen.finetune_js_trajopt_solver.update_solver_dt(scaled_dt)
                finetune_result = motion_gen.finetune_js_trajopt_solver.solve_batch(
                    Goal(
                        current_state=JointState.from_position(
                            finetune_start,
                            joint_names=list(self.arm2_joint_names),
                        ),
                        goal_state=JointState.from_position(
                            finetune_goal,
                            joint_names=list(self.arm2_joint_names),
                        ),
                    ),
                    seed_traj=finetune_seed,
                    num_seeds=num_seeds,
                    newton_iters=None if finetune_attempt == 0 else 4,
                )
                finetune_success = finetune_result.success.reshape(
                    ARM2_JOINT_GOAL_BATCH_CAPACITY,
                    -1,
                ).any(dim=1)
                next_finetune_pending: list[SimpleNamespace] = []
                next_seeds = finetune_result.optimized_seeds.reshape(
                    ARM2_JOINT_GOAL_BATCH_CAPACITY,
                    motion_gen.finetune_js_trajopt_solver.action_horizon,
                    len(self.arm2_joint_names),
                )
                for local_index, item in enumerate(finetune_pending):
                    query_index = int(item.query_index)
                    solve_time_by_query[query_index] += float(finetune_result.solve_time)
                    if bool(finetune_success[local_index]):
                        path = finetune_result.interpolated_solution[local_index].trim_trajectory(
                            0,
                            finetune_result.path_buffer_last_tstep[local_index],
                        )
                        trajectories[query_index] = (
                            path.position.detach()
                            .reshape(-1, len(self.arm2_joint_names))
                            .cpu()
                            .numpy()
                        )
                        attempts_by_query[query_index] = attempt
                        status_by_query[query_index] = str(None)
                    else:
                        item.seed = next_seeds[local_index].clone()
                        next_finetune_pending.append(item)
                finetune_pending = next_finetune_pending
                if not bool(motion_gen.optimize_dt):
                    break

            if finetune_pending:
                finetune_failure_status = (
                    MotionGenStatus.DT_EXCEPTION
                    if finetune_result.debug_info.get("dt_exception", False)
                    else MotionGenStatus.FINETUNE_TRAJOPT_FAIL
                )
                for item in finetune_pending:
                    query_index = int(item.query_index)
                    attempts_by_query[query_index] = attempt
                    status_by_query[query_index] = str(finetune_failure_status)

            pending = [index for index in real_indices if trajectories[index] is None]
            if not pending or time.perf_counter() - solve_started_s > float(timeout_s):
                break

        plans: list[Arm2MotionPlanResult] = []
        for index, target_pose_world in enumerate(target_poses_world):
            trajectory = (
                np.empty((0, len(self.arm2_joint_names)), dtype=np.float64)
                if trajectories[index] is None
                else trajectories[index].astype(np.float64)
            )
            success = bool(trajectory.shape[0] > 0)
            final_qpos7 = trajectory[-1] if success else start_qpos[index]
            final_pose_root = self._fk_pose_root(
                motion_gen.ik_solver,
                final_qpos7,
                link_name=self.hand_root_frame,
            )
            final_pose_world = self._root_pose_to_world(final_pose_root, robot_root_pose_world)
            pos_err_m, rot_err_rad = self._pose_error(final_pose_world, target_pose_world)
            goal_pose_root = self._fk_pose_root(
                motion_gen.ik_solver,
                goal_qpos[index],
                link_name=self.hand_root_frame,
            )
            goal_pose_world = self._root_pose_to_world(goal_pose_root, robot_root_pose_world)
            goal_pos_err_m, goal_rot_err_rad = self._pose_error(
                goal_pose_world,
                target_pose_world,
            )
            plans.append(
                Arm2MotionPlanResult(
                    success=success,
                    arm2_joint_names=self.arm2_joint_names,
                    trajectory=trajectory,
                    final_pose_world=final_pose_world,
                    pos_err_m=float(pos_err_m),
                    rot_err_rad=float(rot_err_rad),
                    status=status_by_query[index],
                    interpolation_dt_s=float(
                        motion_gen.finetune_js_trajopt_solver.interpolation_dt
                    ),
                    used_graph=False,
                    attempts=attempts_by_query[index],
                    trajopt_attempts=1,
                    solve_time=solve_time_by_query[index],
                    trajopt_time=trajopt_time_by_query[index],
                    start_joint_values=start_qpos[index].astype(np.float64),
                    selected_goal_joint_values=goal_qpos[index].astype(np.float64),
                    selected_goal_pos_err_m=float(goal_pos_err_m),
                    selected_goal_rot_err_rad=float(goal_rot_err_rad),
                    mode="batch_joint_goal",
                )
            )
        return plans
