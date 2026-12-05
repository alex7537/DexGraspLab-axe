"""A2D right-hand names shared by the power-grasp RL task."""

RIGHT_HAND_ACTIVE_JOINTS = (
    "joint_hand2_link_1_1",
    "joint_hand2_link_2_1",
    "joint_hand2_link_3_1",
    "joint_hand2_link_4_1",
    "joint_hand2_link_5_1",
    "joint_hand2_link_1_2",
)

RIGHT_HAND_DISTAL_JOINTS = (
    "joint_hand2_link_2_2",
    "joint_hand2_link_3_2",
    "joint_hand2_link_4_2",
    "joint_hand2_link_5_2",
    "joint_hand2_link_1_3",
)

RIGHT_HAND_ALL_JOINTS = RIGHT_HAND_ACTIVE_JOINTS + RIGHT_HAND_DISTAL_JOINTS

RIGHT_HAND_FINGERTIP_LINKS = (
    "hand2_link_1_3",
    "hand2_link_2_2",
    "hand2_link_3_2",
    "hand2_link_4_2",
    "hand2_link_5_2",
)

FINGERTIP_SENSOR_NAMES = tuple(f"{link}_contact" for link in RIGHT_HAND_FINGERTIP_LINKS)

WRIST_BODY_NAME = "hand2_link_0"

ARM2_JOINT_NAMES = tuple(f"joint_arm2_link_{index}" for index in range(1, 8))

# The shipped A2D USD does not expose these relationships as usable PhysX
# mimic metadata, so the action term expands all five distal targets explicitly.
HAND_MIMIC_SPECS = (
    ("joint_hand2_link_2_2", "joint_hand2_link_2_1", 1.0),
    ("joint_hand2_link_3_2", "joint_hand2_link_3_1", 1.0),
    ("joint_hand2_link_4_2", "joint_hand2_link_4_1", 1.0),
    ("joint_hand2_link_5_2", "joint_hand2_link_5_1", 1.0),
    ("joint_hand2_link_1_3", "joint_hand2_link_1_2", 1.6749999523162842),
)
