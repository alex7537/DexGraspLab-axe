"""Long-running spawn process that owns the cuRobo planner for the in-process collector.

The Isaac process keeps all environment state and never creates a cuRobo solver.
Each task carries plain data only; the planning logic itself is the existing
``_select_pregrasp_candidates_multi_env``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PlanningEnvInput:
    env_id: int
    observation: dict[str, np.ndarray]
    joint_order: tuple[str, ...]
    table_height_world: float
    object_bbox_world: np.ndarray
    sampled_candidates: list[Any]


@dataclass(frozen=True)
class PlanningTask:
    envs: tuple[PlanningEnvInput, ...]
    planning_batch_envs: int
    fast_pregrasp_planning: bool


@dataclass(frozen=True)
class PlanningResult:
    planned_by_env: dict[int, list[Any]]
    ik_s: float
    trajopt_s: float
    worker_total_s: float


class _TimedSolver:
    """Accumulate wall time spent in the IK probe and the trajectory-planning calls."""

    def __init__(self, solver: Any) -> None:
        self._solver = solver
        self.ik_s = 0.0
        self.trajopt_s = 0.0

    def probe_batch_ik_goals(self, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return self._solver.probe_batch_ik_goals(*args, **kwargs)
        finally:
            self.ik_s += time.perf_counter() - started

    def plan_batch_via_nearest_ik_goals(self, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return self._solver.plan_batch_via_nearest_ik_goals(*args, **kwargs)
        finally:
            self.trajopt_s += time.perf_counter() - started

    def __getattr__(self, name: str) -> Any:
        return getattr(self._solver, name)


_SOLVER: Any | None = None


def initialize_planning_process(
    joint_value_limits: dict[str, tuple[float, float]],
    log_path: str | None,
) -> None:
    if log_path:
        # Planner output belongs in run.log, including C++/CUDA writes to raw fds.
        import os
        import sys

        log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        os.dup2(log_file.fileno(), 1)
        os.dup2(log_file.fileno(), 2)
        sys.stdout = log_file
        sys.stderr = log_file

    from workflows.a2d_curobo.kinematics import JOINT_VALUE_LIMITS_RAD
    from workflows.a2d_curobo.planning import _make_solver

    global _SOLVER
    # Same limits the Isaac process synced from its first settled observation.
    JOINT_VALUE_LIMITS_RAD.update(joint_value_limits)
    _SOLVER = _make_solver(use_motion_gen_cuda_graph=True)


def plan_candidates(task: PlanningTask) -> PlanningResult:
    from workflows.a2d_curobo.control_math import PREGRASP_POSE_POLICY
    from workflows.a2d_curobo.planning import _select_pregrasp_candidates_multi_env

    if _SOLVER is None:
        raise RuntimeError("planning process is not initialized")
    started = time.perf_counter()
    solver = _TimedSolver(_SOLVER)
    states = [
        SimpleNamespace(
            env_id=env.env_id,
            sampled_candidates=env.sampled_candidates,
            scene=SimpleNamespace(
                observation=env.observation,
                joint_order=list(env.joint_order),
                table_height_world=env.table_height_world,
                # _object_bbox_world() takes min/max over these points.
                object_vertices_world=env.object_bbox_world,
            ),
        )
        for env in task.envs
    ]

    planned_by_env: dict[int, list[Any]] = {}
    grouped: dict[float, list[Any]] = {}
    for state in states:
        grouped.setdefault(round(float(state.scene.table_height_world), 4), []).append(state)
    for compatible_states in grouped.values():
        for start in range(0, len(compatible_states), task.planning_batch_envs):
            chunk = compatible_states[start : start + task.planning_batch_envs]
            chunk_started = time.perf_counter()
            planned_by_env.update(
                _select_pregrasp_candidates_multi_env(
                    solver,
                    chunk,
                    pregrasp_pose_policy=PREGRASP_POSE_POLICY,
                    fast_pregrasp_planning=task.fast_pregrasp_planning,
                )
            )
            print(
                "[a2d-curobo-inprocess] planning solved "
                f"envs={len(chunk)} elapsed_s={time.perf_counter() - chunk_started:.3f}"
            )
    return PlanningResult(
        planned_by_env=planned_by_env,
        ik_s=solver.ik_s,
        trajopt_s=solver.trajopt_s,
        worker_total_s=time.perf_counter() - started,
    )
