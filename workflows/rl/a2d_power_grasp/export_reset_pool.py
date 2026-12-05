"""Export reset-pool entries from successful A2D datagen HDF5 episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dexgrasplab.data.episodes import read_episode


def _last_phase_index(phases: np.ndarray, phase: str) -> int:
    matches = np.flatnonzero(phases == phase)
    if matches.size == 0:
        raise ValueError(f"Trajectory has no '{phase}' phase")
    return int(matches[-1])


def _env_pose(world_pose: np.ndarray, env_origin_world: np.ndarray) -> list[float]:
    pose = np.asarray(world_pose, dtype=np.float64).copy()
    pose[:3] -= env_origin_world
    return pose.astype(float).tolist()


def _episode_entry(path: Path, robot_init_pos: np.ndarray, object_id: str | None) -> dict:
    episode = read_episode(path)
    phases = episode.phases
    pregrasp_index = _last_phase_index(phases, "pregrasp")
    grasp_index = _last_phase_index(phases, "grasp-servo")
    lift_index = len(phases) - 1
    robot_root = np.asarray(
        episode.trajectory["robot_root_pose_world"][grasp_index], dtype=np.float64
    )
    env_origin = robot_root[:3] - robot_init_pos
    pregrasp_wrist = np.asarray(
        episode.trajectory["wrist_pose_world"][pregrasp_index], dtype=np.float64
    )
    grasp_wrist = np.asarray(episode.trajectory["wrist_pose_world"][grasp_index], dtype=np.float64)
    approach_distance = float(np.linalg.norm(grasp_wrist[:3] - pregrasp_wrist[:3]))
    entry = {
        "object_id": object_id
        or str(
            episode.meta.get(
                "target_name",
                episode.meta.get("object_name", "unknown"),
            )
        ),
        "object_pose_env": _env_pose(episode.grasp["object_pose_before_execute"][:], env_origin),
        "arm2_pregrasp_qpos": episode.trajectory["arm2_pos"][pregrasp_index].astype(float).tolist(),
        "arm2_grasp_qpos": episode.trajectory["arm2_pos"][grasp_index].astype(float).tolist(),
        "arm2_lift_qpos": episode.trajectory["arm2_pos"][lift_index].astype(float).tolist(),
        "hand_open_qpos6": episode.trajectory["hand2_pos"][grasp_index].astype(float).tolist(),
        "hand_closed_qpos6": episode.grasp["final_hold_hand_qpos6"][:].astype(float).tolist(),
        "pregrasp_wrist_pose_env": _env_pose(pregrasp_wrist, env_origin),
        "grasp_wrist_pose_env": _env_pose(grasp_wrist, env_origin),
        "approach_distance_m": approach_distance,
        "source_episode": str(path.resolve()),
    }
    for key, width in (
        ("object_pose_env", 7),
        ("arm2_pregrasp_qpos", 7),
        ("arm2_grasp_qpos", 7),
        ("arm2_lift_qpos", 7),
        ("hand_open_qpos6", 6),
        ("hand_closed_qpos6", 6),
    ):
        values = np.asarray(entry[key], dtype=np.float64)
        if values.shape != (width,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} in {path}: shape={values.shape}")
    if not 0.0 < approach_distance <= 0.25:
        raise ValueError(f"Implausible approach distance in {path}: {approach_distance:.4f} m")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--object-id", type=str, default=None)
    parser.add_argument("--robot-init-pos", nargs=3, type=float, default=(0.15, 0.0, 0.0))
    args = parser.parse_args()

    entries = [
        _episode_entry(
            path,
            np.asarray(args.robot_init_pos, dtype=np.float64),
            args.object_id,
        )
        for path in args.episodes
    ]
    payload = {"version": 1, "entries": entries}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(entries)} reset-pool entries to {args.output}")
    for index, entry in enumerate(entries):
        print(
            f"  #{index} object={entry['object_id']} "
            f"approach_distance_m={entry['approach_distance_m']:.4f} "
            f"source={entry['source_episode']}"
        )


if __name__ == "__main__":
    main()
