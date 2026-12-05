"""Shared, camera-free loading of recorded joint trajectories and metadata.

Readers preserve recorded dtypes and physics-frame IDs. Replay callers choose
their own timing and target-recovery rules; loading never resamples a trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np


TRAJECTORY_FIELDS = (
    "phase",
    "physics_frame_id",
    "waist_pos",
    "arm14_pos",
    "arm2_pos",
    "arm2_pos_target",
    "hand2_pos",
    "hand2_all_pos",
    "hand2_pos_target",
    "wrist_pose_world",
    "arm2_eef_pose_world",
    "robot_root_pose_world",
)


def decode_phase_values(values) -> np.ndarray:
    return np.asarray(
        [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values]
    )


@dataclass(frozen=True)
class RecordedEpisode:
    path: Path
    layout: str
    trajectory: dict[str, np.ndarray]
    meta: dict[str, Any]
    grasp: dict[str, np.ndarray]
    scene: dict[str, np.ndarray]
    camera_keys: np.ndarray | None

    @property
    def phases(self) -> np.ndarray:
        return decode_phase_values(self.trajectory["phase"])

    @property
    def physics_frame_ids(self) -> np.ndarray | None:
        values = self.trajectory.get("physics_frame_id")
        return None if values is None else values.astype(np.int64)

    def joint_targets(self, action_source: str) -> np.ndarray:
        suffix = "" if action_source == "executed" else "_target"
        arm_key, hand_key = f"arm2_pos{suffix}", f"hand2_pos{suffix}"
        if arm_key not in self.trajectory or hand_key not in self.trajectory:
            raise KeyError(
                f"HDF5 does not contain {self.layout}/{arm_key} and "
                f"{self.layout}/{hand_key} for --action-source {action_source}"
            )
        arm = np.asarray(self.trajectory[arm_key], dtype=np.float32)
        hand = np.asarray(self.trajectory[hand_key][:, :6], dtype=np.float32)
        if arm.ndim != 2 or arm.shape[1] != 7:
            raise ValueError(f"Expected arm targets shaped (T, 7), got {arm.shape}")
        if hand.ndim != 2 or hand.shape[1] != 6:
            raise ValueError(f"Expected hand targets shaped (T, 6), got {hand.shape}")
        if len(arm) != len(hand):
            raise ValueError(f"Arm/hand trajectory lengths differ: {len(arm)} != {len(hand)}")
        return np.concatenate((arm, hand), axis=1)


def read_episode(path: str | Path) -> RecordedEpisode:
    """Read small state arrays; RGB/depth datasets are deliberately not loaded."""
    path = Path(path)
    with h5py.File(path, "r") as handle:
        if "trajectory/arm2_pos" in handle:
            layout = "trajectory"
        elif "robots/robot/arm2_pos" in handle:
            layout = "robots/robot"
        else:
            raise KeyError(
                "HDF5 must contain arm2_pos and hand2_pos under trajectory or robots/robot"
            )
        group = handle[layout]
        trajectory = {name: group[name][:] for name in TRAJECTORY_FIELDS if name in group}
        camera_keys = (
            decode_phase_values(group["cameras/keys"][:]) if "cameras/keys" in group else None
        )
        grasp = {
            name: value[()]
            for name, value in handle.get("grasp", {}).items()
            if isinstance(value, h5py.Dataset)
        }
        scene = (
            {"object_pose_world": handle["scene/object_pose_world"][:]}
            if "scene/object_pose_world" in handle
            else {}
        )
        meta = dict(handle["meta"].attrs) if "meta" in handle else {}
    return RecordedEpisode(path, layout, trajectory, meta, grasp, scene, camera_keys)


def increasing_physics_rows(frame_ids: np.ndarray) -> np.ndarray:
    """Keep the first row and rows following a strictly increasing frame ID."""
    return np.concatenate((np.asarray([True]), np.diff(frame_ids) > 0))
