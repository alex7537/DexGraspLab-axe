"""Policy observations adapted from KIT basic_grasp_v1_1 for the A2D hand."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse


def filtered_force_vectors_w(env, sensor_names: Sequence[str]) -> torch.Tensor:
    """Return target-filtered force vectors with shape (E, S, 3)."""
    forces = []
    for name in sensor_names:
        sensor: ContactSensor = env.scene.sensors[name]
        matrix = sensor.data.force_matrix_w
        if matrix is None or matrix.ndim != 4 or matrix.shape[1] != 1:
            shape = None if matrix is None else tuple(matrix.shape)
            raise RuntimeError(
                f"Contact sensor '{name}' expected force_matrix_w shape (E, 1, F, 3), got {shape}"
            )
        forces.append(matrix[:, 0, :, :].sum(dim=1))
    return torch.stack(forces, dim=1)


def last_action(env) -> torch.Tensor:
    return env.action_manager.action


def filtered_forces_in_wrist_frame(
    env,
    sensor_names: Sequence[str],
    wrist_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Flatten five target-filtered vectors after rotating world to wrist frame."""
    robot: Articulation = env.scene[wrist_cfg.name]
    wrist_quat_w = robot.data.body_quat_w[:, wrist_cfg.body_ids[0], :]
    forces_w = filtered_force_vectors_w(env, sensor_names)
    wrist_quat = wrist_quat_w.unsqueeze(1).repeat(1, forces_w.shape[1], 1)
    return quat_apply_inverse(wrist_quat, forces_w).flatten(start_dim=1)


def scripted_arm_state(env, action_name: str = "hand") -> torch.Tensor:
    """External close/lift/hold phase plus normalized lift progress."""
    action = env.action_manager.get_term(action_name)
    return torch.cat((action.phase_one_hot, action.lift_progress.unsqueeze(-1)), dim=-1)
