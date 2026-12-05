"""Loading and validation for datagen-derived grasp reset pools."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch


@dataclass(frozen=True)
class ResetPool:
    source_path: Path
    object_ids: tuple[str, ...]
    object_pose_env: torch.Tensor
    arm2_pregrasp_qpos: torch.Tensor
    arm2_grasp_qpos: torch.Tensor
    arm2_lift_qpos: torch.Tensor
    hand_open_qpos6: torch.Tensor
    hand_closed_qpos6: torch.Tensor
    pregrasp_wrist_pose_env: torch.Tensor
    grasp_wrist_pose_env: torch.Tensor
    approach_distance_m: torch.Tensor

    @property
    def count(self) -> int:
        return int(self.object_pose_env.shape[0])


def _stack(entries: list[dict], key: str, width: int) -> torch.Tensor:
    values = torch.tensor([entry[key] for entry in entries], dtype=torch.float32)
    if values.ndim != 2 or values.shape[1] != width:
        raise ValueError(f"Reset-pool field '{key}' must have shape (N, {width}), got {tuple(values.shape)}")
    if not torch.isfinite(values).all():
        raise ValueError(f"Reset-pool field '{key}' contains NaN or Inf")
    return values


def _pose(entries: list[dict], key: str) -> torch.Tensor:
    """Convert the recorded version-1 XYZ/WXYZ poses to Isaac Lab 3 XYZ/XYZW."""
    recorded = _stack(entries, key, 7)
    return recorded[:, [0, 1, 2, 4, 5, 6, 3]]


@lru_cache(maxsize=8)
def load_reset_pool(path: str) -> ResetPool:
    pool_path = Path(path).expanduser().resolve()
    if not pool_path.is_file():
        raise FileNotFoundError(f"A2D power-grasp reset pool does not exist: {pool_path}")

    payload = json.loads(pool_path.read_text(encoding="utf-8"))
    if int(payload.get("version", 0)) != 1:
        raise ValueError(f"Unsupported reset-pool version in {pool_path}: {payload.get('version')}")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Reset pool has no entries: {pool_path}")

    pool = ResetPool(
        source_path=pool_path,
        object_ids=tuple(str(entry["object_id"]) for entry in entries),
        object_pose_env=_pose(entries, "object_pose_env"),
        arm2_pregrasp_qpos=_stack(entries, "arm2_pregrasp_qpos", 7),
        arm2_grasp_qpos=_stack(entries, "arm2_grasp_qpos", 7),
        arm2_lift_qpos=_stack(entries, "arm2_lift_qpos", 7),
        hand_open_qpos6=_stack(entries, "hand_open_qpos6", 6),
        hand_closed_qpos6=_stack(entries, "hand_closed_qpos6", 6),
        pregrasp_wrist_pose_env=_pose(entries, "pregrasp_wrist_pose_env"),
        grasp_wrist_pose_env=_pose(entries, "grasp_wrist_pose_env"),
        approach_distance_m=torch.tensor(
            [float(entry["approach_distance_m"]) for entry in entries], dtype=torch.float32
        ),
    )
    if torch.any(pool.approach_distance_m <= 0.0) or torch.any(pool.approach_distance_m > 0.25):
        raise ValueError(
            "Reset-pool approach distances must be in (0, 0.25] m, got "
            f"{pool.approach_distance_m.tolist()}"
        )
    return pool
