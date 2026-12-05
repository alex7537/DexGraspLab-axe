"""One retained A2D grasp environment and policy interface."""

from isaaclab.envs import ManagerBasedRLEnvCfg, mdp as isaac_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import MassPropertiesCfg, SimulationCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from ..common.constants import FINGERTIP_SENSOR_NAMES
from ..common.multi_object_spawner import EnvIndexedMultiAssetCfg
from ..common import observations as shared_observations
from . import grasp_state as grasp_rewards, observations as phase_observations, rewards
from .actions import A2DGraspHandActionCfg
from .data import MASS_LEVELS_KG, OBJECT_ORDER, TRAIN_OBJECTS, TRAIN_POOL_PATH
from .reset import ResetPairedMasses
from .scene_cfg import A2DGraspSceneCfg, RIGHT_HAND_ACTIVE_CFG, TARGET_CFG, WRIST_CFG
from . import terminations


@configclass
class ActionsCfg:
    hand = A2DGraspHandActionCfg(
        asset_name="robot",
        reset_pool_path=str(TRAIN_POOL_PATH),
        max_hand_target_delta_rad=0.02,
        approach_duration_steps=15,
        preclose_hold_steps=15,
        lift_start_step=60,
        lift_duration_steps=30,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        active_hand_qpos = ObsTerm(
            func=phase_observations.active_hand_joint_pos,
            params={"asset_cfg": RIGHT_HAND_ACTIVE_CFG},
        )
        active_hand_qvel = ObsTerm(
            func=phase_observations.active_hand_joint_vel,
            params={"asset_cfg": RIGHT_HAND_ACTIVE_CFG},
            clip=(-20.0, 20.0),
        )
        last_action = ObsTerm(func=shared_observations.last_action, clip=(-1.0, 1.0))
        fingertip_force = ObsTerm(
            func=shared_observations.filtered_forces_in_wrist_frame,
            params={"sensor_names": FINGERTIP_SENSOR_NAMES, "wrist_cfg": WRIST_CFG},
            clip=(-40.0, 40.0),
        )
        mask = ObsTerm(func=phase_observations.required_finger_mask)
        mass = ObsTerm(func=phase_observations.normalized_object_mass)
        phase = ObsTerm(func=phase_observations.scripted_arm_phase)
        closure_progress = ObsTerm(func=phase_observations.normalized_closure_progress)
        target_closure_progress = ObsTerm(func=phase_observations.target_closure_progress)
        closure_span = ObsTerm(func=phase_observations.normalized_closure_span)
        close_phase_progress = ObsTerm(func=phase_observations.close_phase_progress)
        object_twist = ObsTerm(
            func=phase_observations.object_twist_in_wrist_frame,
            params={"object_cfg": TARGET_CFG, "wrist_cfg": WRIST_CFG},
            clip=(-20.0, 20.0),
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 1

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_from_grasp_pool = EventTerm(
        func=ResetPairedMasses,
        mode="reset",
        params={
            "pool_path": str(TRAIN_POOL_PATH),
            "object_position_perturbation_m": 0.002,
            "object_yaw_perturbation_rad": 0.035,
            "grasp_type_probabilities": (1 / 3, 1 / 3, 1 / 3),
            "fixed_grasp_type": -1,
            "reset_arm_to_pregrasp": True,
            "object_order": OBJECT_ORDER,
            "mass_levels_kg": MASS_LEVELS_KG,
        },
    )


@configclass
class RewardsCfg:
    lift_hold = RewTerm(func=grasp_rewards.GraspState, weight=12.0, params={
        "object_cfg": TARGET_CFG,
        "wrist_cfg": WRIST_CFG,
        "sensor_names": FINGERTIP_SENSOR_NAMES,
        "target_height_m": 0.04,
        "linear_speed_scale": 0.10,
        "angular_speed_scale": 2.0,
        "contact_threshold_n": 0.5,
        "opening_tolerance_fraction": 0.05,
        "stability_floor": 0.25,
        "stability_gain": 0.75,
    })
    contact = RewTerm(
        func=rewards.contact_acquisition_and_retention,
        weight=1.0,
        params={"contact_threshold_n": 0.5, "target_height_m": 0.04},
    )
    pose = RewTerm(func=grasp_rewards.pose_retention, weight=-1.0)
    force_cost = RewTerm(
        func=rewards.quadratic_mass_conditioned_force_cost,
        weight=-1.0,
        params={
            "contact_floor_n": 2.5,
            "load_multiplier": 6.0,
            "friction_coefficient": 1.0,
            "cost_per_newton_squared": 0.002,
            "maximum_cost_per_s": 4.0,
        },
    )
    action_smoothness = RewTerm(func=grasp_rewards.action_smoothness, weight=-0.01)
    outcome = RewTerm(func=grasp_rewards.OutcomeEvents, weight=1.0, params={
        "arm_height_m": 0.04,
        "loss_height_m": 0.02,
        "confirmation_frames": 3,
        "maximum_force_n": 100.0,
        "event_points": 5.0,
    })


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=isaac_mdp.time_out, time_out=True)
    dropped = DoneTerm(
        func=terminations.object_dropped,
        params={"object_cfg": TARGET_CFG, "drop_distance_m": 0.08},
    )
    excessive_force = None
    success = DoneTerm(
        func=terminations.grasp_succeeded,
        params={
            "object_cfg": TARGET_CFG,
            "asset_cfg": RIGHT_HAND_ACTIVE_CFG,
            "sensor_names": FINGERTIP_SENSOR_NAMES,
            "target_height_m": 0.04,
            "contact_threshold_n": 0.01,
            "inactive_closure_tolerance": 0.25,
            "success_after_step": 145,
            "valid_hold_steps": 5,
        },
    )


@configclass
class A2DGraspV30EnvCfg(ManagerBasedRLEnvCfg):
    scene: A2DGraspSceneCfg = A2DGraspSceneCfg(
        num_envs=len(OBJECT_ORDER) * len(MASS_LEVELS_KG) * 2, env_spacing=3.5, replicate_physics=False
    )
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 480.0,
        render_interval=16,
        gravity=(0.0, 0.0, -9.81),
        physics=PhysxCfg(
            solver_type=1,
            max_position_iteration_count=32,
            max_velocity_iteration_count=4,
            bounce_threshold_velocity=0.002,
            enable_ccd=True,
        ),
    )
    decimation: int = 16
    target_mass_kg: float = 0.10
    success_lift_height_m: float = 0.04
    preclose_contact_threshold_n: float = 1.0
    static_linear_speed_mps: float = 0.02
    static_angular_speed_radps: float = 0.2

    def __post_init__(self) -> None:
        ManagerBasedRLEnvCfg.__post_init__(self)
        self.seed = 42
        self.viewer.eye = (2.2, -1.8, 1.4)
        self.viewer.lookat = (0.85, -0.18, 0.60)
        self.episode_length_s = 5.0
        self.sim.physics.enable_stabilization = False

        self.scene.robot.actuators["hand2"] = self.scene.robot.actuators["hand2"].replace(
            stiffness=10.0,
            damping=0.2,
            effort_limit=None,
            effort_limit_sim=10.0,
        )
        template = self.scene.target.spawn
        assets = [
            template.replace(
                usd_path=str(item["usd_path"]),
                scale=tuple(float(value) for value in item["scale"]),
                mass_props=MassPropertiesCfg(mass=0.10),
            )
            for item in TRAIN_OBJECTS
        ]
        if tuple(str(item["id"]) for item in TRAIN_OBJECTS) != OBJECT_ORDER:
            raise ValueError("Object manifest and asset order differ")
        self.scene.target.spawn = EnvIndexedMultiAssetCfg(assets_cfg=assets)
        for sensor_name in FINGERTIP_SENSOR_NAMES:
            getattr(self.scene, sensor_name).filter_prim_paths_expr = [
                "{ENV_REGEX_NS}/Object1/base_link"
            ]
