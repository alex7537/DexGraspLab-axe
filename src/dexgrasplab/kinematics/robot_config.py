"""A2D model inputs shared by the IK solvers and collection workflow.

Defines the right-arm joint order, frames, fingertip offsets and collision spheres.
Solver weights and trajectory acceptance thresholds live in the solver and workflow.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARM_URDF_PATH = PROJECT_ROOT / "assets/usd/robots/A2D_RuiYan_D405/A2D_RuiYan_D405.urdf"
HAND_URDF_RELATIVE_PATH = Path(
    "assets/usd/robots/InspiredHand_RuiYan/Version_3.0"
    "/RuiYan_Hand_Right_Mimic/RuiYan_Hand_Right_Mimic.urdf"
)
HAND_URDF_PATH = PROJECT_ROOT / HAND_URDF_RELATIVE_PATH
DEFAULT_LOCKED_HAND_JOINT_PREFIX = "joint_hand2_link_"


@dataclass(frozen=True)
class HandIKConfig:
    thumb_abd_joint: str
    thumb_flex_joint: str
    middle_flex_joint: str
    thumb_tip_link: str
    middle_tip_link: str
    thumb_tip_offset_local: tuple[float, float, float]
    middle_tip_offset_local: tuple[float, float, float]
    palm_anchor_joint_names: tuple[str, ...]


RIGHT_HAND_IK = HandIKConfig(
    thumb_abd_joint="hand2_joint_link_1_1",
    thumb_flex_joint="hand2_joint_link_1_2",
    middle_flex_joint="hand2_joint_link_3_1",
    thumb_tip_link="hand2_link_1_4",
    middle_tip_link="hand2_link_3_3",
    thumb_tip_offset_local=(0.0, 0.0, -0.001),
    middle_tip_offset_local=(0.0, 0.0, -0.001),
    palm_anchor_joint_names=(
        "hand2_joint_link_1_1", "hand2_joint_link_3_1", "hand2_joint_link_5_1",
    ),
)


WAIST_JOINT_NAMES = ("joint_waist_link", "joint_body_link")
DEFAULT_ARM1_JOINT_NAMES = tuple(f"joint_arm1_link_{index}" for index in range(1, 8))
DEFAULT_ARM2_JOINT_NAMES: tuple[str, ...] = (
    "joint_arm2_link_1",
    "joint_arm2_link_2",
    "joint_arm2_link_3",
    "joint_arm2_link_4",
    "joint_arm2_link_5",
    "joint_arm2_link_6",
    "joint_arm2_link_7",
)
HAND_ACTIVE_JOINT_NAMES = (
    "joint_hand2_link_1_1",
    "joint_hand2_link_2_1",
    "joint_hand2_link_3_1",
    "joint_hand2_link_4_1",
    "joint_hand2_link_5_1",
    "joint_hand2_link_1_2",
)
LEFT_HAND_ACTIVE_JOINT_NAMES = tuple(
    name.replace("hand2", "hand1") for name in HAND_ACTIVE_JOINT_NAMES
)
DEFAULT_LOCKED_JOINT_NAMES: tuple[str, ...] = (
    *WAIST_JOINT_NAMES,
    "joint_hand2_link_1_1",
    "joint_hand2_link_2_1",
    "joint_hand2_link_3_1",
    "joint_hand2_link_4_1",
    "joint_hand2_link_5_1",
    "joint_hand2_link_1_2",
    "joint_hand2_link_2_2",
    "joint_hand2_link_3_2",
    "joint_hand2_link_4_2",
    "joint_hand2_link_5_2",
    "joint_hand2_link_1_3",
)
DEFAULT_LOCKED_JOINT_VALUES: dict[str, float] = {
    # Match the fixed thumb-abduction preshape used by the hand grasp table.
    "joint_hand2_link_1_1": float(np.deg2rad(101.0)),
}
DEFAULT_HAND_ROOT_FRAME = "hand2_link_0"
DEFAULT_ARM2_EEF_FRAME = "arm2_link_7"


A2D_HAND_PREFIX = "joint_hand2_link_"
HAND_SOLVER_PREFIX = "hand2_joint_link_"
A2D_SYNTHETIC_TIP_JOINTS = (
    (
        "hand2_joint_link_1_4",
        "hand2_link_1_3",
        "hand2_link_1_4",
        (0.0289525, 0.028477, 0.0),
        (2.3561945, -1.5707911, 2.3561945),
    ),
    (
        "hand2_joint_link_3_3",
        "hand2_link_3_2",
        "hand2_link_3_3",
        (-0.0426192, -0.015904, 0.0000652),
        (1.5969926, 0.0000036, -1.5707963),
    ),
)


HAND2_COLLISION_LINK_NAMES: tuple[str, ...] = (
    "hand2_link_0",
    "hand2_link_1_1",
    "hand2_link_1_2",
    "hand2_link_1_3",
    "hand2_link_2_1",
    "hand2_link_2_2",
    "hand2_link_3_1",
    "hand2_link_3_2",
    "hand2_link_4_1",
    "hand2_link_4_2",
    "hand2_link_5_1",
    "hand2_link_5_2",
)
COLLISION_LINK_NAMES: tuple[str, ...] = (
    "arm2_link_6",
    "arm2_link_7",
    *HAND2_COLLISION_LINK_NAMES,
)
FIXED_NEIGHBOR_SELF_COLLISION_IGNORE: dict[str, tuple[str, ...]] = {
    # Adjacent kinematic neighbors are modeled with overlapping coarse spheres.
    # These fixed parent-child pairs should not invalidate an arm-only query.
    "arm2_link_6": ("arm2_link_7", "hand2_link_0"),
    "arm2_link_7": ("arm2_link_6", "hand2_link_0", "hand2_link_1_1", "hand2_link_1_2"),
    "hand2_link_0": ("arm2_link_6", "arm2_link_7"),
    "hand2_link_1_1": ("arm2_link_7",),
    "hand2_link_1_2": ("arm2_link_7",),
}
COLLISION_SPHERES: dict[str, list[dict[str, object]]] = {
    "arm2_link_6": [
        {"center": [0.0, 0.0, 0.0], "radius": 0.056},
        # Isaac uses the full convex hull for arm2_link_6; its collision mesh
        # extends about 10cm farther along local -Y than the single sphere.
        {"center": [0.0, -0.055, 0.0], "radius": 0.056},
        {"center": [0.0, -0.105, 0.0], "radius": 0.056},
    ],
    "arm2_link_7": [
        {"center": [0.0, 0.0, 0.0], "radius": 0.055},
    ],
    "hand2_link_0": [
        # Cover the active Isaac SDF palm mesh bottom/side faces.  The older two
        # spheres missed the palm bottom by roughly 5mm, which matters near the
        # target object/table during the pregrasp approach.
        {"center": [0.0, 0.0, 0.020], "radius": 0.053},
        {"center": [0.0, 0.0, 0.045], "radius": 0.048},
        {"center": [0.0, 0.0, 0.095], "radius": 0.048},
    ],
    "hand2_link_1_1": [
        # Fitted against hand2_link_1_1 collision mesh after the URDF collision
        # origin transform, so the thumb base envelope matches the actual link
        # instead of the older oversized/misaligned pack.
        {"center": [-0.015, 0.0, -0.018], "radius": 0.019},
        {"center": [-0.003, 0.0, -0.008], "radius": 0.019},
    ],
    "hand2_link_1_2": [
        {"center": [-0.002, 0.001, 0.0], "radius": 0.012},
        {"center": [0.018, 0.005, 0.0], "radius": 0.012},
        {"center": [0.038, 0.009, 0.0], "radius": 0.012},
    ],
    "hand2_link_1_3": [
        {"center": [0.000, 0.000, 0.0], "radius": 0.014},
        {"center": [0.019, 0.012, 0.0], "radius": 0.015},
        {"center": [0.038, 0.024, 0.0], "radius": 0.014},
    ],
    "hand2_link_2_1": [
        {"center": [-0.006, 0.001, 0.0], "radius": 0.012},
        {"center": [-0.024, 0.001, 0.0], "radius": 0.012},
        {"center": [-0.041, 0.001, 0.0], "radius": 0.011},
    ],
    "hand2_link_2_2": [
        {"center": [-0.008, -0.001, 0.0], "radius": 0.012},
        {"center": [-0.026, -0.004, 0.0], "radius": 0.013},
        {"center": [-0.044, -0.006, 0.0], "radius": 0.012},
        {"center": [-0.052, -0.009, 0.0], "radius": 0.009},
        {"center": [-0.044, -0.015, 0.0], "radius": 0.009},
    ],
    "hand2_link_3_1": [
        {"center": [-0.006, 0.001, 0.0], "radius": 0.012},
        {"center": [-0.026, 0.001, 0.0], "radius": 0.012},
        {"center": [-0.046, 0.001, 0.0], "radius": 0.012},
        {"center": [-0.057, 0.001, 0.0], "radius": 0.009},
    ],
    "hand2_link_3_2": [
        {"center": [-0.008, -0.001, 0.0], "radius": 0.012},
        {"center": [-0.026, -0.004, 0.0], "radius": 0.013},
        {"center": [-0.044, -0.006, 0.0], "radius": 0.012},
        {"center": [-0.052, -0.009, 0.0], "radius": 0.009},
        {"center": [-0.044, -0.015, 0.0], "radius": 0.009},
    ],
    "hand2_link_4_1": [
        {"center": [-0.006, 0.001, 0.0], "radius": 0.012},
        {"center": [-0.024, 0.001, 0.0], "radius": 0.012},
        {"center": [-0.041, 0.001, 0.0], "radius": 0.011},
    ],
    "hand2_link_4_2": [
        {"center": [-0.008, -0.001, 0.0], "radius": 0.012},
        {"center": [-0.026, -0.004, 0.0], "radius": 0.013},
        {"center": [-0.044, -0.006, 0.0], "radius": 0.012},
        {"center": [-0.052, -0.009, 0.0], "radius": 0.009},
        {"center": [-0.044, -0.015, 0.0], "radius": 0.009},
    ],
    "hand2_link_5_1": [
        {"center": [-0.005, 0.001, 0.0], "radius": 0.012},
        {"center": [-0.021, 0.001, 0.0], "radius": 0.012},
        {"center": [-0.037, 0.001, 0.0], "radius": 0.011},
    ],
    "hand2_link_5_2": [
        {"center": [-0.008, -0.001, 0.0], "radius": 0.012},
        {"center": [-0.026, -0.004, 0.0], "radius": 0.013},
        {"center": [-0.044, -0.006, 0.0], "radius": 0.012},
        {"center": [-0.052, -0.009, 0.0], "radius": 0.009},
        {"center": [-0.044, -0.015, 0.0], "radius": 0.009},
    ],
}


def _build_self_collision_ignore() -> dict[str, list[str]]:
    ignore_map: dict[str, list[str]] = {
        link_name: [
            other_name for other_name in HAND2_COLLISION_LINK_NAMES if other_name != link_name
        ]
        for link_name in HAND2_COLLISION_LINK_NAMES
    }
    for link_name, neighbors in FIXED_NEIGHBOR_SELF_COLLISION_IGNORE.items():
        current = ignore_map.setdefault(link_name, [])
        for neighbor_name in neighbors:
            if neighbor_name not in current:
                current.append(neighbor_name)
    return ignore_map


# The hand is locked during arm2 planning, so hand-internal self collisions are
# not resolvable by the planner. Keep hand-vs-world collisions enabled, but
# ignore fixed hand2 internal pairs and immediate arm-hand kinematic neighbors.
SELF_COLLISION_IGNORE: dict[str, list[str]] = _build_self_collision_ignore()

RIGHT_ARM_IK = dict(
    robot_urdf_path=ARM_URDF_PATH,
    arm2_joint_names=DEFAULT_ARM2_JOINT_NAMES,
    locked_joint_names=DEFAULT_LOCKED_JOINT_NAMES,
    base_link="base_link",
    hand_root_frame=DEFAULT_HAND_ROOT_FRAME,
    arm2_eef_frame=DEFAULT_ARM2_EEF_FRAME,
    locked_joint_defaults=DEFAULT_LOCKED_JOINT_VALUES,
    locked_hand_joint_prefix=DEFAULT_LOCKED_HAND_JOINT_PREFIX,
    collision_link_names=COLLISION_LINK_NAMES,
    collision_spheres=COLLISION_SPHERES,
    self_collision_ignore=SELF_COLLISION_IGNORE,
)

HAND_DATA_CONFIG = dict(
    joint_prefix=A2D_HAND_PREFIX, solver_prefix=HAND_SOLVER_PREFIX,
    virtual_joint="joint_hand2_virtual_link", root_frame="hand2_link_0",
    root_candidates=("hand2_link_base", "hand2_link_base_0"),
    tip_joints=A2D_SYNTHETIC_TIP_JOINTS,
)
