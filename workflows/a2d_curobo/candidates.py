from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import threading

import numpy as np

from dexgrasplab.kinematics.antipodal_sampler import AntipodalContactPair
from dexgrasplab.kinematics.hand_tf_ry2 import pose7_to_transform
from workflows.a2d_curobo.geometry import _normalize_vector, _pose_result_at_wrist_pose
from workflows.a2d_curobo.hand_targets import _thumb_preshape_hand_qpos6
from workflows.a2d_curobo.kinematics import (
    build_pregrasp_pose,
    convert_model_root_pose_to_placo_hand_root_pose,
)
from workflows.a2d_curobo.types import PregraspCandidate, SceneContext

OBJECT_LOCAL_PAIR_CACHE_SIZE = 2048
_OBJECT_LOCAL_PAIR_CACHE: dict[
    tuple[str, float, float, float, int], tuple[AntipodalContactPair, ...]
] = {}
_OBJECT_LOCAL_PAIR_CACHE_LOCK = threading.Lock()
RAW_CANDIDATE_POOL_MULTIPLIER = 4
MAX_ANTIPODAL_AXIS_Z_ABS = 0.60
CUROBO_RAW_MIN_APPROACH_DOWNWARD_DOT = float(np.cos(np.deg2rad(60.0)))
CUROBO_RAW_MIN_WRIST_CLEARANCE_M = 0.015
CUROBO_RAW_MIN_PROXY_BOTTOM_CLEARANCE_M = 0.002
RAW_CENTER_SCORE_WEIGHT = 3.0
RAW_APPROACH_SCORE_WEIGHT = 1.0
RAW_PAIR_SCORE_WEIGHT = 0.15
THUMB_FIRST_JOINT_NAME = "hand2_joint_link_1_1"


@dataclass(frozen=True)
class CandidateSampleBatch:
    candidates: list[PregraspCandidate]
    pair_attempts_consumed: int


def _transform_local_pair_to_world(
    pair: AntipodalContactPair, object_pose_world: np.ndarray
) -> AntipodalContactPair:
    transform = pose7_to_transform(np.asarray(object_pose_world, dtype=np.float64).reshape(7))
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    p1_world = rotation @ np.asarray(pair.p1_world, dtype=np.float64).reshape(3) + translation
    p2_world = rotation @ np.asarray(pair.p2_world, dtype=np.float64).reshape(3) + translation
    n1_world = _normalize_vector(rotation @ np.asarray(pair.n1_world, dtype=np.float64).reshape(3))
    n2_world = _normalize_vector(rotation @ np.asarray(pair.n2_world, dtype=np.float64).reshape(3))
    v_world = p2_world - p1_world
    width = float(np.linalg.norm(v_world))
    if width > 1e-12:
        v_world = v_world / width
    else:
        v_world = _normalize_vector(
            rotation @ np.asarray(pair.v_world, dtype=np.float64).reshape(3)
        )
    return AntipodalContactPair(
        p1_world=p1_world.astype(np.float64),
        p2_world=p2_world.astype(np.float64),
        n1_world=n1_world.astype(np.float64),
        n2_world=n2_world.astype(np.float64),
        v_world=np.asarray(v_world, dtype=np.float64),
        width=width,
        p1_face_index=int(pair.p1_face_index),
        p2_face_index=int(pair.p2_face_index),
        p1_angle_rad=float(pair.p1_angle_rad),
        p2_angle_rad=float(pair.p2_angle_rad),
        score=float(pair.score),
    )


def _cached_local_pairs(
    scene: SceneContext,
    *,
    min_width: float,
    max_width: float,
    max_angle_friction_rad: float,
    pair_cache_size: int,
) -> tuple[AntipodalContactPair, ...]:
    sampler = getattr(scene, "object_local_sampler", None)
    sampler_key = str(getattr(scene, "object_local_sampler_key", ""))
    if sampler is None or not sampler_key:
        return ()
    cache_size = max(1, int(pair_cache_size))
    key = (
        sampler_key,
        round(float(min_width), 6),
        round(float(max_width), 6),
        round(float(max_angle_friction_rad), 6),
        cache_size,
    )
    pairs = _OBJECT_LOCAL_PAIR_CACHE.get(key)
    if pairs is None:
        with _OBJECT_LOCAL_PAIR_CACHE_LOCK:
            pairs = _OBJECT_LOCAL_PAIR_CACHE.get(key)
            if pairs is None:
                pairs = tuple(
                    sampler.sample_contact_pairs(
                        num_pairs=cache_size,
                        max_attempts=max(cache_size, cache_size * 4),
                        min_width=min_width,
                        max_width=max_width,
                        max_angle_friction_rad=max_angle_friction_rad,
                        random_seed=0,
                    )
                )
                _OBJECT_LOCAL_PAIR_CACHE[key] = pairs
    return pairs


def _sample_scene_contact_pair(
    scene: SceneContext,
    rng: np.random.Generator,
    *,
    min_width: float,
    max_width: float,
    max_angle_friction_rad: float,
    pair_cache_size: int = 0,
) -> AntipodalContactPair | None:
    if int(pair_cache_size) > 0:
        pairs = _cached_local_pairs(
            scene,
            min_width=min_width,
            max_width=max_width,
            max_angle_friction_rad=max_angle_friction_rad,
            pair_cache_size=pair_cache_size,
        )
        if pairs:
            pair = pairs[int(rng.integers(len(pairs)))]
            return _transform_local_pair_to_world(pair, scene.object_pose_world)
    return scene.sampler.sample_contact_pair(
        rng,
        min_width=min_width,
        max_width=max_width,
        max_angle_friction_rad=max_angle_friction_rad,
    )


def _sample_scene_contact_pair_at_index(
    scene: SceneContext,
    pair_index: int,
    *,
    min_width: float,
    max_width: float,
    max_angle_friction_rad: float,
    pair_cache_size: int = OBJECT_LOCAL_PAIR_CACHE_SIZE,
) -> AntipodalContactPair | None:
    pairs = _cached_local_pairs(
        scene,
        min_width=min_width,
        max_width=max_width,
        max_angle_friction_rad=max_angle_friction_rad,
        pair_cache_size=pair_cache_size,
    )
    if pairs:
        pair = pairs[int(pair_index) % len(pairs)]
        return _transform_local_pair_to_world(pair, scene.object_pose_world)
    rng = np.random.default_rng(int(pair_index))
    return scene.sampler.sample_contact_pair(
        rng,
        min_width=min_width,
        max_width=max_width,
        max_angle_friction_rad=max_angle_friction_rad,
    )


def _center_xy_score(
    contact_midpoint_world: np.ndarray,
    object_center_world: np.ndarray,
    object_xy_radius_m: float,
) -> float:
    center_xy_distance = float(
        np.linalg.norm(
            np.asarray(contact_midpoint_world, dtype=np.float64).reshape(3)[:2]
            - np.asarray(object_center_world, dtype=np.float64).reshape(3)[:2]
        )
    )
    return float(np.clip(1.0 - center_xy_distance / max(0.03, float(object_xy_radius_m)), 0.0, 1.0))


def _approach_topdown_score(approach_downward_dot: float) -> float:
    return float(
        np.clip(
            (float(approach_downward_dot) - float(CUROBO_RAW_MIN_APPROACH_DOWNWARD_DOT))
            / max(1e-6, 1.0 - float(CUROBO_RAW_MIN_APPROACH_DOWNWARD_DOT)),
            0.0,
            1.0,
        )
    )


def _candidate_quality(
    contact_midpoint_world: np.ndarray,
    object_center_world: np.ndarray,
    object_xy_radius_m: float,
    pair_score: float,
    approach_downward_dot: float,
) -> tuple[float, float, float]:
    center_score = _center_xy_score(contact_midpoint_world, object_center_world, object_xy_radius_m)
    approach_score = _approach_topdown_score(approach_downward_dot)
    quality = (
        RAW_CENTER_SCORE_WEIGHT * float(center_score)
        + RAW_APPROACH_SCORE_WEIGHT * float(approach_score)
        + RAW_PAIR_SCORE_WEIGHT * float(np.clip(pair_score, 0.0, 1.0))
    )
    return float(quality), float(center_score), float(approach_score)


def _select_sampler_candidates(
    candidates: list[PregraspCandidate],
    batch_size: int,
    selection_mode: str,
) -> list[PregraspCandidate]:
    limit = int(batch_size)
    if limit <= 0:
        return []
    quality_sorted = sorted(candidates, key=lambda item: item.quality_score, reverse=True)
    if str(selection_mode) != "diversity":
        return quality_sorted[:limit]

    selected: list[PregraspCandidate] = []
    selected_ids: set[int] = set()
    used_pairs: set[int] = set()
    for candidate in quality_sorted:
        pair_key = int(candidate.pair_attempt)
        if pair_key in used_pairs:
            continue
        selected.append(candidate)
        selected_ids.add(id(candidate))
        used_pairs.add(pair_key)
        if len(selected) >= limit:
            return selected

    angle_counts: Counter[int] = Counter(int(round(float(item.angle_deg))) for item in selected)
    for candidate in quality_sorted:
        if id(candidate) in selected_ids:
            continue
        selected.append(candidate)
        selected_ids.add(id(candidate))
        angle_counts[int(round(float(candidate.angle_deg)))] += 1
        if len(selected) >= limit:
            break
    return sorted(
        selected,
        key=lambda item: (
            angle_counts[int(round(float(item.angle_deg)))],
            -float(item.quality_score),
        ),
    )[:limit]


def _collect_raw_candidates(
    scene: SceneContext,
    max_pair_samples: int,
    batch_size: int,
    *,
    approach_angles_rad: tuple[float, ...] | list[float],
    pregrasp_backoff_m: float,
    pair_start_index: int | None = None,
    selection_mode: str = "quality",
) -> CandidateSampleBatch:
    rng = np.random.default_rng()
    candidates: list[PregraspCandidate] = []
    target_candidate_pool = max(
        int(batch_size), int(RAW_CANDIDATE_POOL_MULTIPLIER * int(batch_size))
    )
    raw_sample_attempts = 0
    sampled_pair_count = 0
    pair_angle_tests = 0
    axis_z_reject_count = 0
    downward_reject_count = 0
    wrist_z_reject_count = 0
    proxy_bottom_z_reject_count = 0
    min_tip_width = float(scene.hand_solver.table["d_tip"].min())
    max_tip_width = float(scene.hand_solver.table["d_tip"].max())
    approach_down_world = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)

    while len(candidates) < int(target_candidate_pool) and raw_sample_attempts < int(
        max_pair_samples
    ):
        raw_sample_attempts += 1
        if pair_start_index is None:
            pair = _sample_scene_contact_pair(
                scene,
                rng,
                min_width=min_tip_width,
                max_width=max_tip_width,
                max_angle_friction_rad=float(np.deg2rad(30.0)),
                pair_cache_size=OBJECT_LOCAL_PAIR_CACHE_SIZE,
            )
        else:
            pair = _sample_scene_contact_pair_at_index(
                scene,
                int(pair_start_index) + raw_sample_attempts - 1,
                min_width=min_tip_width,
                max_width=max_tip_width,
                max_angle_friction_rad=float(np.deg2rad(30.0)),
                pair_cache_size=OBJECT_LOCAL_PAIR_CACHE_SIZE,
            )
        if pair is None:
            continue

        sampled_pair_count += 1
        pair_number = sampled_pair_count
        closing_axis_world = _normalize_vector(
            np.asarray(pair.v_world, dtype=np.float64).reshape(3)
        )
        closing_axis_z_abs = abs(float(closing_axis_world[2]))
        if closing_axis_z_abs > float(MAX_ANTIPODAL_AXIS_Z_ABS):
            axis_z_reject_count += 1
            continue
        contact_midpoint_world = 0.5 * (
            np.asarray(pair.p1_world, dtype=np.float32)
            + np.asarray(pair.p2_world, dtype=np.float32)
        )
        contact_min_z = min(float(pair.p1_world[2]), float(pair.p2_world[2]))

        width_solution = None
        for approach_angle_rad in approach_angles_rad:
            if len(candidates) >= int(target_candidate_pool):
                break
            pair_angle_tests += 1
            if width_solution is None:
                width_solution = scene.hand_solver.solve_width_geometry_from_antipodal_contact_pair(
                    pair
                )
            pose_result = scene.hand_solver.build_pose_result_from_width_geometry(
                width_solution,
                pair,
                approach_angle_rad=approach_angle_rad,
            )
            nominal_grasp_model_root_pose_world = np.asarray(
                pose_result.wrist_pose_world,
                dtype=np.float32,
            ).reshape(7)
            approach_axis_world = np.asarray(
                pose_result.approach_axis_world,
                dtype=np.float32,
            ).reshape(3)
            pregrasp_model_root_pose_world = build_pregrasp_pose(
                nominal_grasp_model_root_pose_world,
                approach_axis_world,
                pregrasp_backoff_m,
            )
            nominal_grasp_pose_world = convert_model_root_pose_to_placo_hand_root_pose(
                scene.hand_solver,
                pose_result,
                nominal_grasp_model_root_pose_world,
            )
            execution_grasp_pose_world = convert_model_root_pose_to_placo_hand_root_pose(
                scene.hand_solver,
                pose_result,
                nominal_grasp_model_root_pose_world,
            )
            pregrasp_pose_world = convert_model_root_pose_to_placo_hand_root_pose(
                scene.hand_solver,
                pose_result,
                pregrasp_model_root_pose_world,
            )
            planned_hand_qpos6 = scene.hand_solver.build_ordered_hand_qpos(
                pose_result.active_joint_values
            ).astype(np.float32)
            pregrasp_hold_hand_qpos6 = _thumb_preshape_hand_qpos6(
                scene.open_hand_qpos6,
                planned_hand_qpos6,
                scene.thumb_joint_index,
            )
            downward_dot = float(
                np.dot(_normalize_vector(approach_axis_world), approach_down_world)
            )
            if downward_dot < float(CUROBO_RAW_MIN_APPROACH_DOWNWARD_DOT):
                downward_reject_count += 1
                continue
            min_wrist_z = min(
                float(nominal_grasp_model_root_pose_world[2]),
                float(pregrasp_model_root_pose_world[2]),
            )
            if min_wrist_z < float(scene.table_height_world + CUROBO_RAW_MIN_WRIST_CLEARANCE_M):
                wrist_z_reject_count += 1
                continue
            pregrasp_pose_result = _pose_result_at_wrist_pose(
                pose_result,
                pregrasp_model_root_pose_world,
            )
            grasp_proxy_bottom_z = float(
                scene.collision_checker.min_proxy_bottom_z_world(pose_result)
            )
            pregrasp_proxy_bottom_z = float(
                scene.collision_checker.min_proxy_bottom_z_world(pregrasp_pose_result)
            )
            if min(grasp_proxy_bottom_z, pregrasp_proxy_bottom_z) < float(
                scene.table_height_world + CUROBO_RAW_MIN_PROXY_BOTTOM_CLEARANCE_M
            ):
                proxy_bottom_z_reject_count += 1
                continue
            pair_score = float(getattr(pair, "score", 0.0))
            quality, center_score, approach_score = _candidate_quality(
                contact_midpoint_world=contact_midpoint_world,
                object_center_world=scene.object_center_world,
                object_xy_radius_m=scene.object_xy_radius_m,
                pair_score=pair_score,
                approach_downward_dot=downward_dot,
            )
            candidates.append(
                PregraspCandidate(
                    pair_attempt=pair_number,
                    angle_deg=float(np.degrees(approach_angle_rad)),
                    pair_score=pair_score,
                    width=float(pair.width),
                    pose_result=pose_result,
                    grasp_pose_world=nominal_grasp_pose_world.copy(),
                    execution_grasp_pose_world=execution_grasp_pose_world.copy(),
                    pregrasp_pose_world=pregrasp_pose_world.copy(),
                    planned_hand_qpos6=planned_hand_qpos6.copy(),
                    pregrasp_hold_hand_qpos6=pregrasp_hold_hand_qpos6.copy(),
                    approach_axis_world=approach_axis_world.copy(),
                    contact_midpoint_world=contact_midpoint_world.copy(),
                    contact_min_z=float(contact_min_z),
                    approach_downward_dot=float(downward_dot),
                    quality_score=float(quality),
                    center_score=float(center_score),
                    approach_score=float(approach_score),
                )
            )

    ordered_candidates = _select_sampler_candidates(
        candidates, len(candidates), str(selection_mode)
    )

    print("[a2d-curobo-test] raw sampler candidate summary")
    print("  selection_mode:", selection_mode)
    print("  raw_sample_attempts:", raw_sample_attempts)
    print("  sampled_antipodal_pairs:", sampled_pair_count)
    print("  pair_angle_tests:", pair_angle_tests)
    print("  target_candidate_pool:", target_candidate_pool)
    print("  antipodal_axis_z_abs_max:", MAX_ANTIPODAL_AXIS_Z_ABS)
    print("  antipodal_axis_z_rejects:", axis_z_reject_count)
    print("  min_approach_downward_dot:", CUROBO_RAW_MIN_APPROACH_DOWNWARD_DOT)
    print("  approach_downward_rejects:", downward_reject_count)
    print("  min_wrist_clearance_m:", CUROBO_RAW_MIN_WRIST_CLEARANCE_M)
    print("  wrist_z_rejects:", wrist_z_reject_count)
    print("  min_proxy_bottom_clearance_m:", CUROBO_RAW_MIN_PROXY_BOTTOM_CLEARANCE_M)
    print("  proxy_bottom_z_rejects:", proxy_bottom_z_reject_count)
    print("  raw_candidates:", len(candidates))
    print("  candidates_before_ik:", len(ordered_candidates))
    return CandidateSampleBatch(
        candidates=ordered_candidates,
        pair_attempts_consumed=raw_sample_attempts,
    )
