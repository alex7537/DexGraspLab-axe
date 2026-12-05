"""Expand six active hand joint commands to the physical mimic joints."""

import torch
from .constants import HAND_MIMIC_SPECS, RIGHT_HAND_ACTIVE_JOINTS, RIGHT_HAND_ALL_JOINTS


def expand_active_hand_targets(active_targets: torch.Tensor) -> torch.Tensor:
    """Expand active A2D hand targets from (..., 6) to (..., 11)."""
    if active_targets.shape[-1] != len(RIGHT_HAND_ACTIVE_JOINTS):
        raise ValueError(f"Expected six active hand targets, got {tuple(active_targets.shape)}")
    target_by_name = {
        name: active_targets[..., index]
        for index, name in enumerate(RIGHT_HAND_ACTIVE_JOINTS)
    }
    for target_name, reference_name, scale in HAND_MIMIC_SPECS:
        target_by_name[target_name] = float(scale) * target_by_name[reference_name]
    return torch.stack([target_by_name[name] for name in RIGHT_HAND_ALL_JOINTS], dim=-1)
