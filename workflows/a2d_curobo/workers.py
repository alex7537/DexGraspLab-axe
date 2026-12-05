"""Spawn-pool ownership for sampling and planning workers."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time
from typing import Any

from workflows.a2d_curobo.kinematics import JOINT_VALUE_LIMITS_RAD
from workflows.a2d_curobo.planning_process import initialize_planning_process
from workflows.a2d_curobo.sampling_process import initialize_sampling_process


def _make_planning_executor(log_path: str | None) -> ProcessPoolExecutor:
    """One long-lived spawn worker owns cuRobo; Isaac's process never creates it."""
    return ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_planning_process,
        initargs=(dict(JOINT_VALUE_LIMITS_RAD), log_path),
    )


def _make_sampling_executor(
    worker_count: int,
    initargs: tuple[Any, ...],
) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_sampling_process,
        initargs=initargs,
    )


def _shutdown_process_pool(
    executor: ProcessPoolExecutor | None, *, force: bool
) -> None:
    if executor is None:
        return
    if not force:
        executor.shutdown(wait=True, cancel_futures=True)
        return
    processes = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + 3.0
    for process in processes:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            process.kill()
    for process in processes:
        process.join(timeout=1.0)
