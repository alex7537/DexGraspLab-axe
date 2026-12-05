"""V30 mask-conditioned grasp definitions."""

import torch


TWO_FINGER_PINCH = 0
THREE_FINGER_PINCH = 1
POWER_GRASP = 2
GRASP_NAMES = ("two_finger_pinch", "three_finger_pinch", "power")

MASKS = (
    (1.0, 0.0, 1.0, 0.0, 0.0),
    (1.0, 1.0, 1.0, 0.0, 0.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
)


def masks(device: torch.device | str) -> torch.Tensor:
    return torch.tensor(MASKS, dtype=torch.float32, device=device)


def minimum_contact_fractions(device: torch.device | str) -> torch.Tensor:
    return torch.tensor((1.0, 1.0, 0.8), dtype=torch.float32, device=device)
