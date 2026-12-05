from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Callable
from typing import Any

import numpy as np


@dataclass
class RankedPlanSelection:
    start_joint_values: np.ndarray
    arm_dof: int
    max_goal_trials: int
    prefer_current_branch: bool
    stop_on_first_acceptable_plan: bool
    max_path_excursion_rad: float
    max_path_length_rad: float
    planned_goal_count: int = 0
    failed_plan: Any | None = None
    best_plan: Any | None = None
    best_plan_score: tuple[float, float, float] | None = None
    selected_plan: Any | None = None
    done: bool = False

    def consider(self, plan: Any) -> None:
        if bool(plan.success) and not self.prefer_current_branch and not self.stop_on_first_acceptable_plan:
            self.selected_plan = plan
            self.done = True
            return

        if bool(plan.success):
            trajectory = np.asarray(plan.trajectory, dtype=np.float64).reshape(-1, self.arm_dof)
            if trajectory.shape[0] < 2:
                plan_score = (float("inf"), float("inf"), float("inf"))
            else:
                relative = np.abs(trajectory - self.start_joint_values.reshape(1, -1))
                max_path_excursion = float(np.max(relative))
                path_length = float(np.sum(np.linalg.norm(np.diff(trajectory, axis=0), axis=1)))
                if (
                    not np.all(np.isfinite(trajectory))
                    or max_path_excursion > self.max_path_excursion_rad
                    or path_length > self.max_path_length_rad
                ):
                    self.failed_plan = replace(
                        plan,
                        success=False,
                        trajectory=np.empty((0, self.arm_dof), dtype=np.float64),
                        status="BRANCH_PATH_REJECT",
                    )
                    self.planned_goal_count += 1
                    self._finish_if_exhausted()
                    return
                if self.stop_on_first_acceptable_plan:
                    self.selected_plan = plan
                    self.done = True
                    return
                plan_score = (
                    max_path_excursion,
                    path_length,
                    float(plan.pos_err_m),
                )
            if self.best_plan_score is None or plan_score < self.best_plan_score:
                self.best_plan = plan
                self.best_plan_score = plan_score
            self.planned_goal_count += 1
            self._finish_if_exhausted()
            return

        self.failed_plan = plan
        if not str(plan.status).startswith(("START_", "GOAL_")):
            self.planned_goal_count += 1
        self._finish_if_exhausted()

    def finish(self) -> Any:
        if not self.done:
            self.selected_plan = self.best_plan if self.best_plan is not None else self.failed_plan
            self.done = True
        return self.selected_plan

    def _finish_if_exhausted(self) -> None:
        if self.planned_goal_count >= self.max_goal_trials:
            self.finish()


def select_ranked_plans_in_batches(
    q_goals_by_index: list[list[Any]],
    selections: dict[int, RankedPlanSelection],
    solve_wave: Callable[[list[int], list[Any]], list[Any]],
) -> dict[int, Any]:
    next_goal_index = {index: 0 for index in selections}
    while True:
        batch_indices = [
            index
            for index, selection in selections.items()
            if not selection.done and next_goal_index[index] < len(q_goals_by_index[index])
        ]
        if not batch_indices:
            break
        goals = [q_goals_by_index[index][next_goal_index[index]] for index in batch_indices]
        plans = solve_wave(batch_indices, goals)
        for index, plan in zip(batch_indices, plans):
            selections[index].consider(plan)
            next_goal_index[index] += 1
    return {index: selection.finish() for index, selection in selections.items()}
