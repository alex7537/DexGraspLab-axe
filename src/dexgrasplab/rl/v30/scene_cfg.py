"""Isaac Lab scene for the retained A2D grasp policy."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from dexgrasplab import DEXGRASP_ASSET_DIR

from ..common.constants import RIGHT_HAND_ACTIVE_JOINTS, WRIST_BODY_NAME
from .data import A10_USD_PATH


_REPO_ROOT = Path(__file__).resolve().parents[4]
ROBOT_USD_PATH = _REPO_ROOT / "resources/A2D_RuiYan_D405_V26.usda"
RIGHT_HAND_ACTIVE_CFG = SceneEntityCfg(
    "robot", joint_names=list(RIGHT_HAND_ACTIVE_JOINTS), preserve_order=True
)
WRIST_CFG = SceneEntityCfg("robot", body_names=[WRIST_BODY_NAME], preserve_order=True)
TARGET_CFG = SceneEntityCfg("target")


def _actuator(names):
    return ImplicitActuatorCfg(joint_names_expr=list(names), stiffness=None, damping=None)


_arm1 = [f"joint_arm1_link_{i}" for i in range(1, 8)]
_arm2 = [f"joint_arm2_link_{i}" for i in range(1, 8)]
_hand1 = [f"joint_hand1_link_{finger}_1" for finger in range(1, 6)]
_hand1 += [f"joint_hand1_link_{finger}_2" for finger in range(1, 6)]
_hand1.append("joint_hand1_link_1_3")
_hand2 = [f"joint_hand2_link_{finger}_1" for finger in range(1, 6)]
_hand2 += [f"joint_hand2_link_{finger}_2" for finger in range(1, 6)]
_hand2.append("joint_hand2_link_1_3")
_initial_joint_pos = {
    "joint_waist_link": 0.1,
    "joint_body_link": 0.7,
    "joint_head_link_1": 0.0,
    "joint_head_link_2": 0.34,
    "joint_wheel_link_1": 0.0,
    "joint_wheel_link_2": 0.0,
    **dict(zip(_arm1, (-0.1958, 0.1514, 0.1801, -1.569, -0.1842, -0.0743, 1.6030))),
    **dict(zip(_arm2, (-1.52, 0.93, -1.02, -0.44, -0.53, 0.21, 1.7))),
    **{name: 0.0 for name in (*_hand1, *_hand2)},
}

ROBOT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ROBOT_USD_PATH),
        activate_contact_sensors=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=255),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.15, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        joint_pos=_initial_joint_pos,
    ),
    actuators={
        "body": _actuator(("joint_waist_link", "joint_body_link")),
        "head": _actuator(("joint_head_link_1", "joint_head_link_2")),
        "wheel": _actuator(("joint_wheel_link_1", "joint_wheel_link_2")),
        "arm1": _actuator(_arm1),
        "arm2": _actuator(_arm2),
        "hand1": _actuator(_hand1),
        "hand2": _actuator(_hand2),
    },
)
TABLE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Workbench_1",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(Path(DEXGRASP_ASSET_DIR) / "table/table.usd"),
        scale=(0.0088, 0.0087, 0.01),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.85, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)
    ),
)


def _contact_sensor(link_name: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{link_name}",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object1/Mesh"],
        update_period=0.0,
        history_length=0,
        debug_vis=False,
    )


@configclass
class A2DGraspSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.75, 0.75, 0.75)),
    )
    robot = ROBOT_CFG
    table = TABLE_CFG
    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object1",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(A10_USD_PATH),
            scale=(1.6, 1.6, 1.6),
            activate_contact_sensors=True,
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=255),
            semantic_tags=[("class", "target")],
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0,
                dynamic_friction=1.0,
                friction_combine_mode="max",
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.87616005, -0.18112135, 0.53144932),
            rot=(-0.18201640, -0.68059659, -0.14676869, 0.69434673),
        ),
    )
    hand2_link_1_3_contact = _contact_sensor("hand2_link_1_3")
    hand2_link_2_2_contact = _contact_sensor("hand2_link_2_2")
    hand2_link_3_2_contact = _contact_sensor("hand2_link_3_2")
    hand2_link_4_2_contact = _contact_sensor("hand2_link_4_2")
    hand2_link_5_2_contact = _contact_sensor("hand2_link_5_2")
