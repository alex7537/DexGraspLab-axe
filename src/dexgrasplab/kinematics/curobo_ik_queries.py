"""cuRobo IK queries and ranking of joint goals near a reference posture."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import Mapping, Sequence
import numpy as np
import torch
from curobo.types.math import Pose
from curobo.types.state import JointState
from curobo.rollout.cost.pose_cost import PoseCostMetric
from curobo.wrap.reacher.ik_solver import IKSolver
from .curobo_backend import (
    ARM2_BRANCH_MAX_GOAL_DELTA_RAD,
    ARM2_IK_GOAL_RANKED_CANDIDATES,
    Arm2IKGoalProbeResult,
    OBJECT_WORLD_BUFFER_M,
    _format_counts,
    _format_distribution,
)
from .curobo_backend import CuroboBackend


class CuroboIKQueries(CuroboBackend):

    def _rank_ik_solutions(
        self,
        ik_result: object,
        current_q: torch.Tensor,
        ik_solver: IKSolver,
        target_pose_world: np.ndarray,
        robot_root_pose_world: Sequence[float] | None,
        solve_orientation: bool,
        pos_tolerance_m: float,
        rot_tolerance_rad: float,
        extra_goal_qpos7: torch.Tensor | None = None,
        prefer_current_branch: bool = False,
        branch_max_goal_delta_rad: float | None = None,
        log_selection: bool = True,
        diagnostics: dict[str, int] | None = None,
        append_extra_goal: bool = True,
        prepared: SimpleNamespace | None = None,
    ) -> list[torch.Tensor]:
        if prepared is None:
            q_all = ik_result.solution.reshape(-1, current_q.numel())
            raw_q_count = int(q_all.shape[0])
            solver_success = torch.ones((q_all.shape[0],), dtype=torch.bool, device=q_all.device)
            if hasattr(ik_result, "success"):
                raw_success = torch.as_tensor(
                    ik_result.success, dtype=torch.bool, device=q_all.device
                ).reshape(-1)
                if raw_success.numel() == q_all.shape[0]:
                    solver_success = raw_success
            solver_success = solver_success.detach().cpu().numpy()
            solver_success_count = int(solver_success.sum())
            extra_goal_count = 0
            if extra_goal_qpos7 is not None and append_extra_goal:
                q_all = torch.cat([q_all, extra_goal_qpos7.reshape(1, -1)], dim=0)
                extra_goal_count = 1
            preferred_q = None
            if extra_goal_qpos7 is not None and bool(
                torch.all(torch.isfinite(extra_goal_qpos7)).detach().cpu().item()
            ):
                preferred_q = extra_goal_qpos7.reshape(-1)
            if (
                preferred_q is None
                and bool(prefer_current_branch)
                and bool(torch.all(torch.isfinite(current_q)).detach().cpu().item())
            ):
                preferred_q = current_q.reshape(-1)
        else:
            q_all = prepared.q_all
            raw_q_count = q_all.shape[0] - 1
            solver_success = prepared.solver_success
            solver_success_count = int(solver_success.sum())
            extra_goal_count = 1
            preferred_q = extra_goal_qpos7.reshape(-1)

        valid_goals: list[torch.Tensor] = []
        valid_scores: list[tuple[float, ...]] = []
        target_pose_world = np.asarray(target_pose_world, dtype=np.float64).reshape(7)
        finite_count = 0
        reject_nonfinite = 0
        reject_solver = 0
        reject_pos = 0
        reject_rot = 0
        reject_branch = 0
        best_pos_err_m = float("inf")
        best_pos_rot_err_rad = float("inf")
        best_rot_err_rad = float("inf")
        best_rot_pos_err_m = float("inf")
        branch_goal_delta_limit_rad = float(
            ARM2_BRANCH_MAX_GOAL_DELTA_RAD
            if branch_max_goal_delta_rad is None
            else branch_max_goal_delta_rad
        )
        if prepared is None:
            # Batch FK and distance reductions once instead of synchronizing for each seed.
            finite_mask = torch.isfinite(q_all).all(dim=1).detach().cpu().numpy()
            fk_mask = finite_mask.copy()
            fk_mask[:raw_q_count] &= solver_success
            fk_indices = np.flatnonzero(fk_mask)
            fk_poses_root = np.empty((q_all.shape[0], 7), dtype=np.float64)
            if fk_indices.size:
                indices = torch.as_tensor(fk_indices, device=q_all.device, dtype=torch.long)
                kin_state = ik_solver.kinematics.get_state(
                    q_all[indices], link_name=self.hand_root_frame
                )
                fk_poses_root[fk_indices] = (
                    torch.cat(
                        (
                            kin_state.ee_position.reshape(-1, 3),
                            kin_state.ee_quaternion.reshape(-1, 4),
                        ),
                        dim=1,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
            delta = torch.abs(q_all - current_q)
            distance_columns = [delta.sum(dim=1), delta.max(dim=1).values]
            if preferred_q is not None:
                preferred_delta = torch.abs(q_all - preferred_q)
                distance_columns.extend(
                    (preferred_delta.sum(dim=1), preferred_delta.max(dim=1).values)
                )
            else:
                distance_columns.extend(
                    (torch.zeros_like(distance_columns[0]), torch.zeros_like(distance_columns[0]))
                )
            distances = torch.stack(distance_columns, dim=1).detach().cpu().numpy()
        else:
            finite_mask = prepared.finite_mask
            fk_poses_root = prepared.fk_poses_root
            distances = prepared.distances
        for q_index, q_candidate in enumerate(q_all):
            if q_index < raw_q_count and not bool(
                solver_success[min(q_index, solver_success.shape[0] - 1)]
            ):
                reject_solver += 1
                continue
            if not finite_mask[q_index]:
                reject_nonfinite += 1
                continue
            finite_count += 1
            fk_pose_world = self._root_pose_to_world(fk_poses_root[q_index], robot_root_pose_world)
            pos_err_m, rot_err_rad = self._pose_error(fk_pose_world, target_pose_world)
            if pos_err_m < best_pos_err_m:
                best_pos_err_m = float(pos_err_m)
                best_pos_rot_err_rad = float(rot_err_rad)
            if rot_err_rad < best_rot_err_rad:
                best_rot_err_rad = float(rot_err_rad)
                best_rot_pos_err_m = float(pos_err_m)
            if pos_err_m > float(pos_tolerance_m):
                reject_pos += 1
                continue
            if solve_orientation:
                if rot_err_rad > float(rot_tolerance_rad):
                    reject_rot += 1
                    continue
            elif rot_err_rad > float(self.position_only_max_goal_rot_err_rad):
                reject_rot += 1
                continue
            q_delta, max_joint_delta, preferred_q_delta, preferred_max_joint_delta = map(
                float, distances[q_index]
            )
            if (
                bool(prefer_current_branch)
                and preferred_q is not None
                and preferred_max_joint_delta > branch_goal_delta_limit_rad
            ):
                reject_branch += 1
                continue
            valid_goals.append(q_candidate)
            pos_bucket_m = float(np.floor(pos_err_m / 0.003) * 0.003)
            rot_bucket_rad = float(np.floor(rot_err_rad / np.deg2rad(5.0)) * np.deg2rad(5.0))
            if bool(prefer_current_branch) and preferred_q is not None:
                valid_scores.append(
                    (
                        preferred_max_joint_delta,
                        preferred_q_delta,
                        pos_bucket_m,
                        rot_bucket_rad,
                        max_joint_delta,
                        q_delta,
                    )
                )
            else:
                valid_scores.append(
                    (
                        pos_bucket_m,
                        rot_bucket_rad,
                        preferred_max_joint_delta,
                        preferred_q_delta,
                        max_joint_delta,
                        q_delta,
                    )
                )
        best_pos_text = "inf" if not np.isfinite(best_pos_err_m) else f"{best_pos_err_m:.4f}"
        best_pos_rot_text = (
            "inf"
            if not np.isfinite(best_pos_rot_err_rad)
            else f"{np.rad2deg(best_pos_rot_err_rad):.1f}"
        )
        best_rot_text = (
            "inf" if not np.isfinite(best_rot_err_rad) else f"{np.rad2deg(best_rot_err_rad):.1f}"
        )
        best_rot_pos_text = (
            "inf" if not np.isfinite(best_rot_pos_err_m) else f"{best_rot_pos_err_m:.4f}"
        )
        if diagnostics is not None:
            diagnostics.update(
                raw=raw_q_count,
                solver_success=solver_success_count,
                reject_solver=reject_solver,
                reject_nonfinite=reject_nonfinite,
                reject_pos=reject_pos,
                reject_rot=reject_rot,
                reject_branch=reject_branch,
                valid=len(valid_goals),
            )
        if bool(log_selection):
            print(
                "[a2d-curobo] q_goal selection "
                f"solve_orientation={bool(solve_orientation)} "
                f"raw={raw_q_count} extra={extra_goal_count} "
                f"preferred_ref={preferred_q is not None} "
                f"solver_success={solver_success_count} finite={finite_count} "
                f"valid={len(valid_goals)} selected={min(len(valid_goals), ARM2_IK_GOAL_RANKED_CANDIDATES)} "
                f"reject_solver={reject_solver} reject_nonfinite={reject_nonfinite} reject_pos={reject_pos} reject_rot={reject_rot} "
                f"reject_branch={reject_branch} "
                f"pose_first_scored={not bool(prefer_current_branch)} "
                f"best_pos={best_pos_text}m@rot={best_pos_rot_text}deg "
                f"best_rot={best_rot_text}deg@pos={best_rot_pos_text}m "
                f"pos_tol={float(pos_tolerance_m):.4f}m rot_tol={np.rad2deg(float(rot_tolerance_rad)):.1f}deg"
            )
        if not valid_goals:
            return []
        ranked_indices = sorted(range(len(valid_scores)), key=lambda i: valid_scores[i])
        return [valid_goals[index] for index in ranked_indices[:ARM2_IK_GOAL_RANKED_CANDIDATES]]


    def probe_batch_ik_goals(
        self,
        hand_root_poses_world: Sequence[Sequence[float]],
        seed_joint_values_by_name: Sequence[Mapping[str, float]],
        robot_root_pose_world: Sequence[float] | None = None,
        solve_orientation: bool = True,
        orientation_task_weight: float | None = None,
        table_height_world: float | None = None,
        object_bbox_world: Sequence[Sequence[float]] | None = None,
        object_bbox_buffer_m: float | None = OBJECT_WORLD_BUFFER_M,
        ik_return_seeds: int | None = None,
        ik_num_seeds: int | None = None,
        preferred_goal_qpos7_by_index: Sequence[Sequence[float] | None] | None = None,
        goal_pos_tolerance_m: float | None = None,
        goal_rot_tolerance_rad: float | None = None,
        prefer_current_branch: bool = False,
        branch_max_goal_delta_rad: float | None = None,
        log_selection: bool = False,
    ) -> list[Arm2IKGoalProbeResult]:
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

        locked_keys = [self._locked_key(self._locked_joint_values(seed)) for seed in seed_values]
        if any(locked_key != locked_keys[0] for locked_key in locked_keys[1:]):
            grouped_indices: dict[tuple[float, ...], list[int]] = {}
            for index, locked_key in enumerate(locked_keys):
                grouped_indices.setdefault(locked_key, []).append(index)
            group_sizes = sorted(
                (len(indices) for indices in grouped_indices.values()), reverse=True
            )
            print(
                "[a2d-curobo] ik_goal_probe_batch locked-key split "
                f"groups={len(grouped_indices)} total={len(seed_values)} "
                f"top_group_sizes={group_sizes[:8]}"
            )
            merged_results: list[Arm2IKGoalProbeResult | None] = [None] * len(seed_values)
            for group_indices in grouped_indices.values():
                group_results = self.probe_batch_ik_goals(
                    hand_root_poses_world=[target_poses_world[index] for index in group_indices],
                    seed_joint_values_by_name=[seed_values[index] for index in group_indices],
                    robot_root_pose_world=robot_root_pose_world,
                    solve_orientation=solve_orientation,
                    orientation_task_weight=orientation_task_weight,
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
                    branch_max_goal_delta_rad=branch_max_goal_delta_rad,
                    log_selection=log_selection,
                )
                for local_index, result in enumerate(group_results):
                    merged_results[group_indices[local_index]] = result
            return [result for result in merged_results if result is not None]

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
        seed_config = torch.stack(seed_rows, dim=1)
        num_ik_seeds = max(1, int(self.num_seeds if ik_num_seeds is None else ik_num_seeds))
        return_ik_seeds = max(
            1,
            int(min(num_ik_seeds, 32 if ik_return_seeds is None else ik_return_seeds)),
        )
        ik_result = ik_solver.solve_batch(
            goal,
            retract_config=start_q,
            seed_config=seed_config,
            return_seeds=return_ik_seeds,
            num_seeds=num_ik_seeds,
        )
        ik_solver.update_pose_cost_metric(PoseCostMetric.reset_metric())

        prepared_rows = None
        if all(q is not None for q in preferred_q_tensors):
            # Fuse FK and distance reductions across candidates; ranking stays per target.
            preferred_q_batch = torch.stack(preferred_q_tensors)
            q_batch = torch.cat((ik_result.solution, preferred_q_batch[:, None, :]), dim=1)
            solver_success = ik_result.success.detach().cpu().numpy().astype(bool)
            finite_mask = torch.isfinite(q_batch).all(dim=-1).detach().cpu().numpy()
            fk_mask = finite_mask.copy()
            fk_mask[:, :-1] &= solver_success
            fk_indices = np.flatnonzero(fk_mask.reshape(-1))
            fk_poses_root = np.empty((*q_batch.shape[:2], 7), dtype=np.float64)
            if fk_indices.size:
                indices = torch.as_tensor(fk_indices, device=q_batch.device, dtype=torch.long)
                kin_state = ik_solver.kinematics.get_state(
                    q_batch.reshape(-1, q_batch.shape[-1])[indices],
                    link_name=self.hand_root_frame,
                )
                fk_poses_root.reshape(-1, 7)[fk_indices] = (
                    torch.cat(
                        (
                            kin_state.ee_position.reshape(-1, 3),
                            kin_state.ee_quaternion.reshape(-1, 4),
                        ),
                        dim=1,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
            delta = torch.abs(q_batch - start_q[:, None, :])
            preferred_delta = torch.abs(q_batch - preferred_q_batch[:, None, :])
            distances = (
                torch.stack(
                    (
                        delta.sum(dim=-1),
                        delta.max(dim=-1).values,
                        preferred_delta.sum(dim=-1),
                        preferred_delta.max(dim=-1).values,
                    ),
                    dim=-1,
                )
                .detach()
                .cpu()
                .numpy()
            )
            prepared_rows = [
                SimpleNamespace(
                    q_all=q_batch[i],
                    solver_success=solver_success[i],
                    finite_mask=finite_mask[i],
                    fk_poses_root=fk_poses_root[i],
                    distances=distances[i],
                )
                for i in range(len(seed_values))
            ]

        results: list[Arm2IKGoalProbeResult] = []
        q_goal_counts: list[int] = []
        selection_counts: Counter[str] = Counter()
        for index, target_pose_world in enumerate(target_poses_world):
            selection_diagnostics: dict[str, int] = {}
            ik_result_item = SimpleNamespace(
                solution=ik_result.solution[index],
                success=(
                    None
                    if getattr(ik_result, "success", None) is None
                    else ik_result.success[index]
                ),
            )
            q_goals = self._rank_ik_solutions(
                ik_result_item,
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
                branch_max_goal_delta_rad=branch_max_goal_delta_rad,
                log_selection=bool(log_selection),
                diagnostics=selection_diagnostics,
                prepared=None if prepared_rows is None else prepared_rows[index],
            )
            selection_counts.update(selection_diagnostics)
            q_goal_counts.append(len(q_goals))
            if not q_goals:
                results.append(
                    Arm2IKGoalProbeResult(
                        success=False,
                        arm2_joint_names=self.arm2_joint_names,
                        selected_goal_joint_values=None,
                        selected_goal_pos_err_m=float("inf"),
                        selected_goal_rot_err_rad=float("inf"),
                        status=(
                            "IK_BRANCH_REJECT"
                            if selection_diagnostics["reject_branch"]
                            else (
                                "IK_POSE_REJECT"
                                if selection_diagnostics["solver_success"]
                                else "IK_SOLVER_FAIL"
                            )
                        ),
                    )
                )
                continue
            q_goal_np = q_goals[0].detach().reshape(-1).cpu().numpy()
            goal_pose_root = self._fk_pose_root(
                ik_solver, q_goal_np, link_name=self.hand_root_frame
            )
            goal_pose_world = self._root_pose_to_world(goal_pose_root, robot_root_pose_world)
            goal_pos_err_m, goal_rot_err_rad = self._pose_error(goal_pose_world, target_pose_world)
            results.append(
                Arm2IKGoalProbeResult(
                    success=True,
                    arm2_joint_names=self.arm2_joint_names,
                    selected_goal_joint_values=q_goal_np.astype(np.float64),
                    selected_goal_pos_err_m=float(goal_pos_err_m),
                    selected_goal_rot_err_rad=float(goal_rot_err_rad),
                    status="OK",
                    ranked_goal_joint_values=torch.stack(q_goals)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64),
                )
            )
        statuses = Counter(str(result.status) or "OK" for result in results)
        success_count = sum(bool(result.success) for result in results)
        print(
            "[a2d-curobo] ik_goal_probe_batch "
            f"batch={len(results)} success={success_count}/{len(results)} "
            f"status_counts={_format_counts(statuses)} "
            f"q_goals={_format_distribution(q_goal_counts, precision=1)} "
            f"preferred_refs={sum(value is not None for value in preferred_values)}/{len(preferred_values)}"
        )
        print(f"[a2d-curobo] ik_goal_probe_batch seed_counts={dict(selection_counts)}")
        return results

    def _checked_precomputed_ik_result(
        self,
        goals: np.ndarray | None,
        ik_solver: IKSolver,
    ) -> SimpleNamespace:
        """Recheck limits and collisions against the current locked robot/world."""
        values = np.empty((0, len(self.arm2_joint_names))) if goals is None else np.asarray(goals)
        if values.ndim != 2 or values.shape[1] != len(self.arm2_joint_names):
            raise ValueError("Precomputed IK goals must have shape (n_goals, 7).")
        q = torch.as_tensor(values, device=self.tensor_args.device, dtype=self.tensor_args.dtype)
        limits = ik_solver.kinematics.get_joint_limits().position
        usable = (
            torch.isfinite(q).all(dim=1) & (q >= limits[0]).all(dim=1) & (q <= limits[1]).all(dim=1)
        )
        success = torch.zeros(q.shape[0], dtype=torch.bool, device=q.device)
        indices = torch.nonzero(usable, as_tuple=False).reshape(-1)
        if indices.numel():
            metrics = ik_solver.check_constraints(
                JointState.from_position(q[indices], joint_names=list(self.arm2_joint_names))
            )
            success[indices] = metrics.feasible.reshape(indices.numel(), -1).all(dim=1)
        return SimpleNamespace(solution=q, success=success)
