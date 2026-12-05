"""The validated collection control profile; values are applied directly."""

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class ExecutionSettings:
    pregrasp_backoff_m: float = 0.1
    grasp_approach_extra_m: float = 0.0
    lift_offset_m: float = 0.1
    lift_max_joint_delta_rad: float = 0.08
    lift_wrist_pos_tol_m: float = 0.04
    max_joint_delta_rad: float = 10.0
    thumb_preshape_steps: int = 12
    thumb_preshape_repeat_steps: int = 1
    finger_close_extra_rad: float = 0.18
    thumb_flex_close_extra_rad: float = 0.03


@dataclass(frozen=True)
class HandExecutionSettings:
    guarded_main_close_step_rad: float = 0.048
    guarded_main_close_repeat_steps: int = 2
    guarded_side_close_step_rad: float = 0.04
    guarded_side_close_repeat_steps: int = 2
    guarded_close_progress_eps_rad: float = 3.75e-05
    guarded_close_max_rounds: int = 140
    guarded_close_stall_rounds: int = 2
    guarded_thumb_close_stall_rounds: int = 4
    guarded_thumb_settle_steps: int = 2
    guarded_main_settle_steps: int = 3
    guarded_final_settle_steps: int = 3
    guarded_post_lock_error_eps_rad: float = 0.04363323129985824
    guarded_post_lock_progress_eps_rad: float = 0.0005
    guarded_post_lock_stall_rounds: int = 6
    guarded_post_lock_max_rounds: int = 15
    thumb_flex_close_extra_rad: float = 0.03


@dataclass(frozen=True)
class CollectionSettings:
    execution: ExecutionSettings = field(default_factory=ExecutionSettings)
    hand: HandExecutionSettings = field(default_factory=HandExecutionSettings)
    squeeze_rounds: int = 3
    squeeze_steps: int = 13
    squeeze_repeat_steps: int = 2
    finger_squeeze_step_rad: float = 0.025
    thumb_flex_squeeze_step_rad: float = 0.02


def build_collection_settings() -> CollectionSettings:
    return CollectionSettings()


GRASP_EXECUTION_BACKOFF_M = 0.008
APPROACH_ANGLE_DEGREES = [30, 45, 60, 75, 90, 105, 120, 135, 150]
APPROACH_ANGLES_RAD = [float(np.deg2rad(d)) for d in APPROACH_ANGLE_DEGREES]
THUMB_FIRST_JOINT_NAME = "hand2_joint_link_1_1"
EXECUTE_WRIST_POS_TOL_M = 0.025
EXECUTE_WRIST_ROT_TOL_RAD = float(np.deg2rad(15.0))
PREGRASP_SOLVE_ORIENTATION = True
GRASP_EXECUTE_SOLVE_ORIENTATION = True
PREGRASP_ORIENTATION_WEIGHT = 0.06
MIN_VALID_OBJECT_BBOX_Z_M = 0.20
MAX_VALID_OBJECT_BBOX_Z_M = 1.50
