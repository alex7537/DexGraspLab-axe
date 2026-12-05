"""Native Isaac Lab scene and reset events for A2D data collection."""

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedEnvCfg, mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from dexgrasplab import USD_ASSET_DIR
from dexgrasplab.rl.v30.scene_cfg import ROBOT_CFG, TABLE_CFG, A2DGraspSceneCfg


@configclass
class EmptyCfg:
    pass


@configclass
class CollectionEventsCfg:
    reset_scene = EventTermCfg(
        func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
    )
    randomize_target = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object1"),
            "pose_range": {"x": (-0.08, 0.08), "y": (-0.10, 0.10), "yaw": (-math.pi, math.pi)},
            "velocity_range": {},
        },
    )


def _tip(link):
    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{link}",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object1/Mesh"],
        update_period=0.0, history_length=0,
    )


@configclass
class CollectionSceneCfg(InteractiveSceneCfg):
    robot = ROBOT_CFG.replace(
        spawn=ROBOT_CFG.spawn.replace(
            usd_path=str(Path(USD_ASSET_DIR) / "robots/A2D_RuiYan_D405_Fixed/A2D_RuiYan_D405_Fixed.usd")
        ),
    )
    workbench_1 = AssetBaseCfg(
        prim_path=TABLE_CFG.prim_path, spawn=TABLE_CFG.spawn,
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=TABLE_CFG.init_state.pos, rot=TABLE_CFG.init_state.rot
        ),
    )
    object1 = A2DGraspSceneCfg().target.replace(
        spawn=A2DGraspSceneCfg().target.spawn.replace(
            usd_path=str(Path(USD_ASSET_DIR) / "rigid_objects/A10V1/usd/A10.usd")
        ),
        init_state=A2DGraspSceneCfg().target.init_state.replace(
            pos=(0.85, -0.105, 0.78), rot=(0.0, 0.0, 0.0, 1.0)
        ),
    )
    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )
    head_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/head_camera_rgb_link/head_camera_rgb",
        data_types=["rgb", "depth"], width=640, height=480, spawn=None,
    )
    wrist_camera_right = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/wrist_camera_1/camera_rgb/wrist_camera_1_rgb",
        data_types=["rgb", "depth"], width=640, height=480, spawn=None,
    )
    hand2_link_1_3_contact = _tip("hand2_link_1_3")
    hand2_link_2_2_contact = _tip("hand2_link_2_2")
    hand2_link_3_2_contact = _tip("hand2_link_3_2")
    hand2_link_4_2_contact = _tip("hand2_link_4_2")
    hand2_link_5_2_contact = _tip("hand2_link_5_2")


@configclass
class CollectionEnvCfg(ManagerBasedEnvCfg):
    scene: CollectionSceneCfg = CollectionSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True)
    actions: EmptyCfg = EmptyCfg()
    observations: EmptyCfg = EmptyCfg()
    events: CollectionEventsCfg = CollectionEventsCfg()
    sim = sim_utils.SimulationCfg(
        dt=1 / 120, render_interval=4,
        physics=PhysxCfg(solver_type=1, max_position_iteration_count=32,
                         max_velocity_iteration_count=4, bounce_threshold_velocity=0.002),
    )
    decimation: int = 4
    seed: int = 42
    enable_random: bool = True
    enable_grasp_pose_ik: bool = True
    a2d_table_height_world: float = 0.50
    target_entry: dict | None = None

    def __post_init__(self):
        super().__post_init__()
        # The source USD's 5.7e8 Nm/rad, zero-damping arm drives oscillate
        # during continuous targets in PhysX 6.2. Use native implicit PD drives.
        for name in ("arm1", "arm2"):
            self.scene.robot.actuators[name] = self.scene.robot.actuators[name].replace(
                stiffness=10000.0, damping=200.0
            )
