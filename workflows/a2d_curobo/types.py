from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from workflows.a2d_curobo.config import CollectionSettings, build_collection_settings

from dexgrasplab.kinematics.antipodal_sampler import AntipodalSampler
from dexgrasplab.kinematics.hand_kinematics import HandKinematics
from dexgrasplab.kinematics.hand_proxy_collision_checker import (
    HandProxyCollisionChecker,
)

if TYPE_CHECKING:
    from dexgrasplab.kinematics.hand_ik_placo import (
        PlacoHandIKSolver,
    )


@dataclass(frozen=True)
class PregraspCandidate:
    pair_attempt: int
    angle_deg: float
    pair_score: float
    width: float
    pose_result: object
    grasp_pose_world: np.ndarray
    execution_grasp_pose_world: np.ndarray
    pregrasp_pose_world: np.ndarray
    planned_hand_qpos6: np.ndarray
    pregrasp_hold_hand_qpos6: np.ndarray
    approach_axis_world: np.ndarray
    contact_midpoint_world: np.ndarray
    contact_min_z: float
    approach_downward_dot: float
    quality_score: float = float("nan")
    center_score: float = float("nan")
    approach_score: float = float("nan")


@dataclass(frozen=True)
class SceneContext:
    observation: dict[str, np.ndarray]
    current_robot_root_pose_world: np.ndarray
    current_wrist_pose_world: np.ndarray
    sampler: AntipodalSampler
    hand_solver: PlacoHandIKSolver | None
    hand_kinematics: HandKinematics
    joint_order: list[str]
    thumb_joint_index: int
    open_hand_qpos6: np.ndarray
    collision_checker: HandProxyCollisionChecker
    object_vertices_world: np.ndarray
    object_name: str
    object_pose_world: np.ndarray
    object_center_world: np.ndarray
    object_xy_radius_m: float
    object_min_z: float
    object_max_z: float
    table_height_world: float
    object_local_sampler: AntipodalSampler | None = None
    object_local_sampler_key: str = ""


@dataclass
class ActiveEpisodeState:
    recorder: Any
    object_pose_before_execute: np.ndarray
    observation: dict[str, np.ndarray]
    grasp_target: np.ndarray
    hold_hand_qpos6: np.ndarray | None = None
    object_pose_after_lift: np.ndarray | None = None
    execute_start_time: float = 0.0


@dataclass
class CollectorEnvState:
    env_id: int
    object_name: str
    candidate_pairs: int
    batch_size: int
    output_dir: Path
    settings: CollectionSettings = field(default_factory=build_collection_settings)
    scene: SceneContext | None = None
    selected: Any | None = None
    reset_observation: dict[str, np.ndarray] | None = None
    sampled_candidates: list[Any] | None = None
    planned_candidates: list[Any] | None = None
    active_episode: ActiveEpisodeState | None = None
    success_count: int = 0


def clear_collector_state(state: CollectorEnvState) -> None:
    state.reset_observation = None
    state.sampled_candidates = None
    state.planned_candidates = None
    state.selected = None
    state.active_episode = None
    state.scene = None
