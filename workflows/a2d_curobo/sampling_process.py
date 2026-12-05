"""Spawn-worker candidate sampling for the rolling collector."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from workflows.a2d_curobo.types import PregraspCandidate


HAND_GT_FIELDS = (
    "hand_root_link_name",
    "hand_joint_names",
    "hand_active_joint_names",
    "hand_link_names",
    "hand_joint_parent_links",
    "hand_joint_child_links",
    "hand_joint_axes",
    "hand_joint_local_poses_parent",
    "hand_joint_local_poses_child",
    "hand_joint_mimic_reference_joints",
    "hand_joint_mimic_reference_axes",
    "hand_joint_mimic_target_axes",
    "hand_joint_mimic_gearing",
    "hand_joint_mimic_offsets",
)


@dataclass(frozen=True)
class SamplingTask:
    env_id: int
    object_pose_world: np.ndarray
    open_hand_qpos6: np.ndarray
    table_height_world: float
    pair_start_index: int
    pair_count: int
    batch_size: int
    selection_mode: str
    approach_angles_rad: tuple[float, ...]
    pregrasp_backoff_m: float


@dataclass(frozen=True)
class SamplingResult:
    env_id: int
    candidates: list[PregraspCandidate]
    pair_attempts_consumed: int


_HAND_RESOURCES: Any | None = None
_VERTICES_LOCAL: np.ndarray | None = None
_FACES: np.ndarray | None = None
_OBJECT_LOCAL_SAMPLER: Any | None = None
_OBJECT_LOCAL_SAMPLER_KEY = ""


def initialize_sampling_process(
    hand_gt_data: dict[str, Any],
    vertices_local: np.ndarray,
    faces: np.ndarray,
    log_path: str | None = None,
) -> None:
    import numpy as np

    if log_path:
        # Spawned workers do not inherit the parent's sys.stdout redirection, and
        # Placo's C++ warnings write to the raw file descriptors.
        import os
        import sys

        log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        os.dup2(log_file.fileno(), 1)
        os.dup2(log_file.fileno(), 2)
        sys.stdout = log_file
        sys.stderr = log_file

    from dexgrasplab.kinematics.hand_ik_placo import (
        PlacoHandIKSolver,
    )
    from dexgrasplab.kinematics.hand_kinematics import HandKinematics
    from workflows.a2d_curobo.candidates import (
        OBJECT_LOCAL_PAIR_CACHE_SIZE,
        _cached_local_pairs,
    )
    from workflows.a2d_curobo.geometry import HAND_URDF_PATH
    from workflows.a2d_curobo.scene import (
        SharedHandResources,
        _cached_object_local_sampler,
    )

    global _HAND_RESOURCES
    global _VERTICES_LOCAL
    global _FACES
    global _OBJECT_LOCAL_SAMPLER
    global _OBJECT_LOCAL_SAMPLER_KEY

    hand_kinematics = HandKinematics.from_gt_data(hand_gt_data)
    _HAND_RESOURCES = SharedHandResources(
        hand_kinematics=hand_kinematics,
        hand_solver=PlacoHandIKSolver(hand_kinematics, urdf_path=HAND_URDF_PATH),
    )
    _VERTICES_LOCAL = np.asarray(vertices_local, dtype=np.float64)
    _FACES = np.asarray(faces, dtype=np.int32)
    _OBJECT_LOCAL_SAMPLER, _OBJECT_LOCAL_SAMPLER_KEY = _cached_object_local_sampler(
        _VERTICES_LOCAL,
        _FACES,
    )
    _cached_local_pairs(
        SimpleNamespace(
            object_local_sampler=_OBJECT_LOCAL_SAMPLER,
            object_local_sampler_key=_OBJECT_LOCAL_SAMPLER_KEY,
        ),
        min_width=float(_HAND_RESOURCES.hand_solver.table["d_tip"].min()),
        max_width=float(_HAND_RESOURCES.hand_solver.table["d_tip"].max()),
        max_angle_friction_rad=float(np.deg2rad(30.0)),
        pair_cache_size=OBJECT_LOCAL_PAIR_CACHE_SIZE,
    )


def sample_candidates(task: SamplingTask) -> SamplingResult:
    import numpy as np

    from dexgrasplab.kinematics.antipodal_sampler import (
        AntipodalSampler,
    )
    from dexgrasplab.kinematics.hand_proxy_collision_checker import (
        HandProxyCollisionChecker,
    )
    from workflows.a2d_curobo.candidates import (
        CandidateSampleBatch,
        _collect_raw_candidates,
    )
    from workflows.a2d_curobo.config import THUMB_FIRST_JOINT_NAME
    from workflows.a2d_curobo.geometry import _build_world_vertices

    if (
        _HAND_RESOURCES is None
        or _VERTICES_LOCAL is None
        or _FACES is None
        or _OBJECT_LOCAL_SAMPLER is None
    ):
        raise RuntimeError("sampling process is not initialized")

    object_pose_world = np.asarray(task.object_pose_world, dtype=np.float64).reshape(7)
    vertices_world = _build_world_vertices(_VERTICES_LOCAL, object_pose_world)
    object_bbox_min = vertices_world.min(axis=0)
    object_bbox_max = vertices_world.max(axis=0)
    object_center_world = 0.5 * (object_bbox_min + object_bbox_max)
    joint_order = list(_HAND_RESOURCES.hand_kinematics.active_joint_names)
    scene = SimpleNamespace(
        sampler=AntipodalSampler(vertices_world, _FACES),
        hand_solver=_HAND_RESOURCES.hand_solver,
        thumb_joint_index=joint_order.index(THUMB_FIRST_JOINT_NAME),
        open_hand_qpos6=np.asarray(task.open_hand_qpos6, dtype=np.float32).reshape(6),
        collision_checker=HandProxyCollisionChecker(),
        object_pose_world=object_pose_world.astype(np.float32),
        object_center_world=object_center_world.astype(np.float32),
        object_xy_radius_m=0.5
        * float(np.linalg.norm(object_bbox_max[:2] - object_bbox_min[:2])),
        table_height_world=float(task.table_height_world),
        object_local_sampler=_OBJECT_LOCAL_SAMPLER,
        object_local_sampler_key=_OBJECT_LOCAL_SAMPLER_KEY,
    )
    batch: CandidateSampleBatch = _collect_raw_candidates(
        scene,
        max_pair_samples=int(task.pair_count),
        batch_size=int(task.batch_size),
        approach_angles_rad=task.approach_angles_rad,
        pregrasp_backoff_m=float(task.pregrasp_backoff_m),
        pair_start_index=int(task.pair_start_index),
        selection_mode=str(task.selection_mode),
    )
    return SamplingResult(
        env_id=int(task.env_id),
        candidates=batch.candidates,
        pair_attempts_consumed=int(batch.pair_attempts_consumed),
    )
