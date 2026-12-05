from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from workflows.a2d_curobo import config as a2d_config
from workflows.a2d_curobo.actions import ARM2_JOINT_NAMES
from workflows.a2d_curobo.control_math import (
    PLAN_GRASP_MIN_PROXY_BOTTOM_CLEARANCE_M,
    SUCCESS_LIFT_HEIGHT_M,
    execution_bite_pose_world,
)
from workflows.a2d_curobo.planning import _plan_score, _trajectory_cost
from workflows.a2d_curobo.scene import _pose_translation_shift_m
from workflows.a2d_curobo.types import CollectorEnvState


RECORDED_CAMERA_KEYS = (
    "rgb_head",
    "depth_head",
    "rgb_right_hand",
    "depth_right_hand",
)


class EpisodeRecorder:
    def __init__(self) -> None:
        self.phase_labels: list[str] = []
        self.arm2_pos_target: list[np.ndarray] = []
        self.hand2_pos_target: list[np.ndarray] = []
        self.waist_pos: list[np.ndarray] = []
        self.arm14_pos: list[np.ndarray] = []
        self.arm2_pos: list[np.ndarray] = []
        self.hand2_pos: list[np.ndarray] = []
        self.hand2_all_pos: list[np.ndarray] = []
        self.wrist_pose_world: list[np.ndarray] = []
        self.arm2_eef_pose_world: list[np.ndarray] = []
        self.robot_root_pose_world: list[np.ndarray] = []
        self.physics_tick_ids: list[int] = []
        self.camera_frames: dict[str, list[np.ndarray]] = {key: [] for key in RECORDED_CAMERA_KEYS}

    @staticmethod
    def _fixed_obs_array(observation: dict[str, np.ndarray], key: str, size: int) -> np.ndarray:
        values = np.asarray(observation.get(key, []), dtype=np.float32).reshape(-1)
        output = np.zeros(size, dtype=np.float32)
        output[: min(values.size, size)] = values[:size]
        return output

    @staticmethod
    def _arm2_pos_from_observation(observation: dict[str, np.ndarray]) -> np.ndarray:
        arm_values = np.asarray(observation.get("arm_joints_states", []), dtype=np.float32).reshape(
            -1
        )
        if arm_values.size >= 14:
            return arm_values[-7:].copy()
        if arm_values.size >= 7:
            return arm_values[:7].copy()
        return np.zeros(7, dtype=np.float32)

    @staticmethod
    def _hand2_pos_from_observation(observation: dict[str, np.ndarray]) -> np.ndarray:
        for key in ("hand_right_joints_states", "hand_joints_states"):
            values = np.asarray(observation.get(key, []), dtype=np.float32).reshape(-1)
            if values.size >= 6:
                return values[:6].copy()
        return np.zeros(6, dtype=np.float32)

    @staticmethod
    def _hand2_all_pos_from_observation(observation: dict[str, np.ndarray]) -> np.ndarray:
        for key in ("hand_right_all_joints_states", "hand_all_joints_states"):
            values = np.asarray(observation.get(key, []), dtype=np.float32).reshape(-1)
            if values.size >= 11:
                return values[:11].copy()
        return np.zeros(11, dtype=np.float32)

    def observer(
        self,
        label: str,
        observation: dict[str, np.ndarray],
        arm2_target: np.ndarray | None,
        hand2_target: np.ndarray | None,
    ) -> None:
        self.phase_labels.append(str(label))
        observed_arm_target = self._fixed_obs_array(observation, "arm2_joints_target", 7)
        if not np.any(np.isfinite(observed_arm_target)) or not np.any(
            np.abs(observed_arm_target) > 1.0e-8
        ):
            observed_arm_target = np.asarray(
                arm2_target if arm2_target is not None else np.zeros(7),
                dtype=np.float32,
            ).reshape(-1)[:7]
        self.arm2_pos_target.append(observed_arm_target.copy())
        self.hand2_pos_target.append(
            np.asarray(hand2_target if hand2_target is not None else np.zeros(6), dtype=np.float32)
            .reshape(-1)[:6]
            .copy()
        )
        self.waist_pos.append(self._fixed_obs_array(observation, "waist_joints_states", 2))
        self.arm14_pos.append(self._fixed_obs_array(observation, "arm_joints_states", 14))
        self.arm2_pos.append(self._arm2_pos_from_observation(observation))
        self.hand2_pos.append(self._hand2_pos_from_observation(observation))
        self.hand2_all_pos.append(self._hand2_all_pos_from_observation(observation))
        self.wrist_pose_world.append(self._fixed_obs_array(observation, "wrist_pose_world", 7))
        self.arm2_eef_pose_world.append(
            self._fixed_obs_array(observation, "arm2_eef_pose_world", 7)
        )
        self.robot_root_pose_world.append(
            self._fixed_obs_array(observation, "robot_root_pose_world", 7)
        )
        physics_tick_id = np.asarray(
            observation.get("collection_physics_tick_id", []),
            dtype=np.int64,
        ).reshape(-1)
        self.physics_tick_ids.append(int(physics_tick_id[0]) if physics_tick_id.size else -1)
        for key in RECORDED_CAMERA_KEYS:
            frame = observation.get(key)
            if isinstance(frame, np.ndarray) and frame.ndim >= 2:
                self.camera_frames[key].append(np.asarray(frame).copy())

    @property
    def n_steps(self) -> int:
        return len(self.phase_labels)


@dataclass(frozen=True)
class RecordingSettings:
    success_lift_height_m: float
    lift_offset_m: float
    plan_grasp_min_proxy_bottom_clearance_m: float


def _write_string_dataset(group: Any, name: str, values: list[str], string_dtype: Any) -> None:
    group.create_dataset(name, data=np.asarray(values, dtype=object), dtype=string_dtype)


def _stack_camera_frames(frames: list[np.ndarray], expected_steps: int) -> np.ndarray | None:
    if not frames:
        return None
    if len(frames) != expected_steps:
        raise ValueError(f"Camera frames ({len(frames)}) must match trajectory steps ({expected_steps})")
    return np.stack(frames, axis=0)


def episode_output_path(output_dir: Path, index: int) -> Path:
    return Path(output_dir) / "success" / f"episode_{index:06d}_success.hdf5"


def save_curobo_episode_hdf5(
    output_path: Path,
    recorder: EpisodeRecorder,
    selected: Any,
    scene: Any,
    object_pose_before_execute: np.ndarray,
    object_pose_after_execute: np.ndarray,
    hold_hand_qpos6: np.ndarray,
    lift_height_m: float,
    disturbance_shift_m: float,
    settings: RecordingSettings,
    plan_score: Callable[[Any], Sequence[float]],
    trajectory_cost: Callable[[Any], float],
    execution_bite_pose_world: Callable[[Any], np.ndarray | None],
    arm2_joint_names: Sequence[str],
) -> None:
    import h5py

    output_path.parent.mkdir(parents=True, exist_ok=True)
    string_dtype = h5py.string_dtype(encoding="utf-8")
    candidate = selected.candidate
    bite_pose_world = execution_bite_pose_world(candidate)
    if bite_pose_world is None:
        bite_pose_world = candidate.execution_grasp_pose_world.copy()

    with h5py.File(output_path, "w") as h5_file:
        meta_group = h5_file.create_group("meta")
        meta_group.attrs["object_name"] = scene.object_name
        meta_group.attrs["success"] = True
        meta_group.attrs["success_lift_height_m"] = float(settings.success_lift_height_m)
        meta_group.attrs["lift_height_m"] = float(lift_height_m)
        meta_group.attrs["lift_offset_m"] = float(settings.lift_offset_m)
        meta_group.attrs["disturbance_shift_m"] = float(disturbance_shift_m)
        meta_group.attrs["num_steps"] = int(recorder.n_steps)
        meta_group.attrs["candidate_index"] = int(selected.index)
        meta_group.attrs["pair_attempt"] = int(candidate.pair_attempt)
        meta_group.attrs["sample_angle_deg"] = float(candidate.angle_deg)
        meta_group.attrs["plan_score"] = np.asarray(plan_score(selected), dtype=np.float32)
        meta_group.attrs["curobo_pregrasp_status"] = str(selected.pregrasp_plan.status)
        meta_group.attrs["curobo_grasp_status"] = str(selected.grasp_plan.status)
        meta_group.attrs["plan_grasp_min_proxy_bottom_clearance_m"] = float(
            settings.plan_grasp_min_proxy_bottom_clearance_m
        )

        scene_group = h5_file.create_group("scene")
        scene_group.create_dataset(
            "object_pose_world", data=np.asarray(scene.object_pose_world, dtype=np.float32)
        )
        scene_group.create_dataset(
            "object_vertices_world", data=np.asarray(scene.object_vertices_world, dtype=np.float32)
        )
        scene_group.create_dataset(
            "object_center_world", data=np.asarray(scene.object_center_world, dtype=np.float32)
        )
        scene_group.attrs["object_xy_radius_m"] = float(scene.object_xy_radius_m)
        scene_group.attrs["table_height_world"] = float(scene.table_height_world)

        grasp_group = h5_file.create_group("grasp")
        grasp_group.create_dataset(
            "object_pose_before_execute",
            data=np.asarray(object_pose_before_execute, dtype=np.float32),
        )
        grasp_group.create_dataset(
            "object_pose_after_execute",
            data=np.asarray(object_pose_after_execute, dtype=np.float32),
        )
        grasp_group.create_dataset(
            "pregrasp_pose_world", data=np.asarray(candidate.pregrasp_pose_world, dtype=np.float32)
        )
        grasp_group.create_dataset(
            "grasp_pose_world", data=np.asarray(candidate.grasp_pose_world, dtype=np.float32)
        )
        grasp_group.create_dataset(
            "execution_grasp_pose_world",
            data=np.asarray(candidate.execution_grasp_pose_world, dtype=np.float32),
        )
        grasp_group.create_dataset(
            "bite_pose_world", data=np.asarray(bite_pose_world, dtype=np.float32)
        )
        grasp_group.create_dataset(
            "approach_axis_world", data=np.asarray(candidate.approach_axis_world, dtype=np.float32)
        )
        grasp_group.create_dataset(
            "planned_hand_qpos6", data=np.asarray(candidate.planned_hand_qpos6, dtype=np.float32)
        )
        grasp_group.create_dataset(
            "pregrasp_hold_hand_qpos6",
            data=np.asarray(candidate.pregrasp_hold_hand_qpos6, dtype=np.float32),
        )
        grasp_group.create_dataset(
            "final_hold_hand_qpos6", data=np.asarray(hold_hand_qpos6, dtype=np.float32)
        )
        grasp_group.attrs["quality_score"] = float(candidate.quality_score)
        grasp_group.attrs["center_score"] = float(candidate.center_score)
        grasp_group.attrs["approach_score"] = float(candidate.approach_score)
        grasp_group.attrs["approach_downward_dot"] = float(candidate.approach_downward_dot)

        plans_group = h5_file.create_group("curobo_plan")
        plans_group.create_dataset(
            "pregrasp_arm2_qpos",
            data=np.asarray(selected.pregrasp_plan.trajectory, dtype=np.float32).reshape(
                -1, len(arm2_joint_names)
            ),
        )
        plans_group.create_dataset(
            "grasp_arm2_qpos",
            data=np.asarray(selected.grasp_plan.trajectory, dtype=np.float32).reshape(
                -1, len(arm2_joint_names)
            ),
        )
        plans_group.attrs["pregrasp_pos_err_m"] = float(selected.pregrasp_plan.pos_err_m)
        plans_group.attrs["pregrasp_rot_err_rad"] = float(selected.pregrasp_plan.rot_err_rad)
        plans_group.attrs["grasp_pos_err_m"] = float(selected.grasp_plan.pos_err_m)
        plans_group.attrs["grasp_rot_err_rad"] = float(selected.grasp_plan.rot_err_rad)
        plans_group.attrs["pregrasp_motion_cost"] = float(trajectory_cost(selected.pregrasp_plan))
        plans_group.attrs["grasp_motion_cost"] = float(trajectory_cost(selected.grasp_plan))

        trajectory_group = h5_file.create_group("trajectory")
        _write_string_dataset(trajectory_group, "phase", recorder.phase_labels, string_dtype)
        trajectory_group.create_dataset(
            "arm2_pos_target", data=np.stack(recorder.arm2_pos_target, axis=0).astype(np.float32)
        )
        trajectory_group.create_dataset(
            "hand2_pos_target", data=np.stack(recorder.hand2_pos_target, axis=0).astype(np.float32)
        )
        trajectory_group.create_dataset(
            "physics_frame_id",
            data=np.asarray(recorder.physics_tick_ids, dtype=np.int64),
        )
        trajectory_group.create_dataset(
            "waist_pos", data=np.stack(recorder.waist_pos, axis=0).astype(np.float32)
        )
        trajectory_group.create_dataset(
            "arm14_pos", data=np.stack(recorder.arm14_pos, axis=0).astype(np.float32)
        )
        trajectory_group.create_dataset(
            "arm2_pos", data=np.stack(recorder.arm2_pos, axis=0).astype(np.float32)
        )
        trajectory_group.create_dataset(
            "hand2_pos", data=np.stack(recorder.hand2_pos, axis=0).astype(np.float32)
        )
        trajectory_group.create_dataset(
            "hand2_all_pos", data=np.stack(recorder.hand2_all_pos, axis=0).astype(np.float32)
        )
        trajectory_group.create_dataset(
            "wrist_pose_world", data=np.stack(recorder.wrist_pose_world, axis=0).astype(np.float32)
        )
        trajectory_group.create_dataset(
            "arm2_eef_pose_world",
            data=np.stack(recorder.arm2_eef_pose_world, axis=0).astype(np.float32),
        )
        trajectory_group.create_dataset(
            "robot_root_pose_world",
            data=np.stack(recorder.robot_root_pose_world, axis=0).astype(np.float32),
        )
        _write_string_dataset(
            trajectory_group, "arm2_joint_names", list(arm2_joint_names), string_dtype
        )
        _write_string_dataset(
            trajectory_group, "hand2_joint_order", list(scene.joint_order), string_dtype
        )

        camera_group = trajectory_group.create_group("cameras")
        recorded_camera_keys: list[str] = []
        for key in RECORDED_CAMERA_KEYS:
            frames = recorder.camera_frames.get(key, [])
            stacked_frames = _stack_camera_frames(frames, recorder.n_steps)
            if stacked_frames is None:
                continue
            camera_group.create_dataset(
                key,
                data=stacked_frames,
                compression="lzf",
            )
            recorded_camera_keys.append(key)
        _write_string_dataset(camera_group, "keys", recorded_camera_keys, string_dtype)


@dataclass(frozen=True)
class SaveJob:
    env_id: int
    output_path: Path
    recorder: Any
    selected: Any
    scene: Any
    object_pose_before_execute: np.ndarray
    object_pose_after_execute: np.ndarray
    hold_hand_qpos6: np.ndarray
    lift_height_m: float
    disturbance_shift_m: float
    settings: a2d_config.CollectionSettings


def write_save_job(job: SaveJob) -> Path:
    save_curobo_episode_hdf5(
        output_path=job.output_path,
        recorder=job.recorder,
        selected=job.selected,
        scene=job.scene,
        object_pose_before_execute=job.object_pose_before_execute,
        object_pose_after_execute=job.object_pose_after_execute,
        hold_hand_qpos6=job.hold_hand_qpos6,
        lift_height_m=job.lift_height_m,
        disturbance_shift_m=job.disturbance_shift_m,
        settings=RecordingSettings(
            success_lift_height_m=SUCCESS_LIFT_HEIGHT_M,
            lift_offset_m=job.settings.execution.lift_offset_m,
            plan_grasp_min_proxy_bottom_clearance_m=(PLAN_GRASP_MIN_PROXY_BOTTOM_CLEARANCE_M),
        ),
        plan_score=_plan_score,
        trajectory_cost=_trajectory_cost,
        execution_bite_pose_world=lambda candidate: execution_bite_pose_world(
            candidate,
            job.settings.execution,
        ),
        arm2_joint_names=ARM2_JOINT_NAMES,
    )
    print(f"[a2d-curobo-inprocess] env {job.env_id} saved: {job.output_path}")
    return job.output_path


def detach_successful_episode(
    collector: CollectorEnvState,
    object_pose_after: np.ndarray,
) -> SaveJob:
    episode = collector.active_episode
    collector.success_count += 1
    episode.object_pose_after_lift = object_pose_after.copy()
    lift_height_m = float(object_pose_after[2] - episode.object_pose_before_execute[2])
    return SaveJob(
        env_id=collector.env_id,
        output_path=episode_output_path(
            collector.output_dir,
            collector.success_count,
        ),
        recorder=episode.recorder,
        selected=collector.selected,
        scene=collector.scene,
        object_pose_before_execute=episode.object_pose_before_execute.copy(),
        object_pose_after_execute=object_pose_after.copy(),
        hold_hand_qpos6=np.asarray(
            episode.hold_hand_qpos6,
            dtype=np.float32,
        )
        .reshape(-1)[:6]
        .copy(),
        lift_height_m=lift_height_m,
        disturbance_shift_m=_pose_translation_shift_m(
            object_pose_after,
            episode.object_pose_before_execute,
        ),
        settings=collector.settings,
    )
