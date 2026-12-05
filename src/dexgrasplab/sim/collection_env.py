"""Task I/O adapter over Isaac Lab's native ManagerBasedEnv.

The collector's persisted pose format is XYZ/WXYZ. Isaac Lab 3 uses XYZ/XYZW;
conversion happens only at this adapter's recording/planning boundary.
"""

from collections.abc import Sequence
import numpy as np
import torch

from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs.mdp.actions import DifferentialInverseKinematicsActionCfg
from isaaclab.utils.math import quat_mul, quat_from_euler_xyz, subtract_frame_transforms

from dexgrasplab.rl.common.constants import (
    ARM2_JOINT_NAMES, RIGHT_HAND_ACTIVE_JOINTS, RIGHT_HAND_ALL_JOINTS,
    FINGERTIP_SENSOR_NAMES, HAND_MIMIC_SPECS, WRIST_BODY_NAME,
)
from dexgrasplab.rl.common.hand_actions import expand_active_hand_targets
from .scenes.collection_cfg import CollectionEnvCfg
from .utils.gt_data import build_hand_env_gt_data


def _recorded_pose(native_pose):
    return native_pose[..., [0, 1, 2, 6, 3, 4, 5]].detach().cpu().numpy().astype(np.float32)


class CollectionSession:
    """Expose the collector's batch commands using native Isaac Lab objects."""

    def __init__(self, cfg: CollectionEnvCfg):
        from pxr import Usd, UsdPhysics

        asset_stage = Usd.Stage.Open(cfg.scene.object1.spawn.usd_path)
        default = asset_stage.GetDefaultPrim()
        bodies = [p for p in asset_stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(bodies) != 1:
            raise ValueError("Collection targets must contain exactly one rigid body")
        suffix = str(bodies[0].GetPath())[len(str(default.GetPath())):]
        for name in FINGERTIP_SENSOR_NAMES:
            getattr(cfg.scene, name).filter_prim_paths_expr = [cfg.scene.object1.prim_path + suffix]
        self.env = ManagerBasedEnv(cfg)
        self.cfg, self.scene, self.sim = cfg, self.env.scene, self.env.sim
        self.num_envs, self.device = self.env.num_envs, self.env.device
        self.robot, self.target = self.scene["robot"], self.scene["object1"]
        self._active_target_entry = cfg.target_entry
        self._stable_pose_index_by_env = {}
        names = {
            "waist": ("joint_waist_link", "joint_body_link"),
            "arms": tuple(f"joint_arm{s}_link_{i}" for s in (1, 2) for i in range(1, 8)),
            "arm2": ARM2_JOINT_NAMES,
            "left": tuple(n.replace("hand2", "hand1") for n in RIGHT_HAND_ACTIVE_JOINTS),
            "right": RIGHT_HAND_ACTIVE_JOINTS,
            "left_all": tuple(n.replace("hand2", "hand1") for n in RIGHT_HAND_ALL_JOINTS),
            "right_all": RIGHT_HAND_ALL_JOINTS,
        }
        self.joints = {key: self.robot.find_joints(list(value), preserve_order=True)[0] for key, value in names.items()}
        self.wrist_id = self.robot.find_bodies(WRIST_BODY_NAME)[0][0]
        self.eef_id = self.robot.find_bodies("arm2_link_7")[0][0]
        self._has_robot_cameras = all(n in self.scene.sensors for n in ("head_camera", "wrist_camera_right"))
        self.arm2_targets = self.robot.data.joint_pos.torch[:, self.joints["arm2"]].clone()
        ik_cfg = DifferentialInverseKinematicsActionCfg(
            asset_name="robot", joint_names=list(ARM2_JOINT_NAMES), body_name=WRIST_BODY_NAME,
            controller=DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=False, ik_method="dls",
                ik_params={"lambda_val": 0.05}, joint_limit_avoidance_gain=0.1,
            ),
        )
        self.ik = ik_cfg.class_type(ik_cfg, self.env)
        self._pose_commands = torch.zeros((self.num_envs, 7), device=self.device)
        self._pose_commands[:, 6] = 1.0
        self._pose_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._pose_envs = set()

    @property
    def unwrapped(self):
        return self

    def close(self):
        self.env.close()

    def _ids(self, env_ids: Sequence[int]):
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def reset_envs(self, env_ids):
        ids = self._ids(env_ids)
        self.env.reset(env_ids=ids)
        entry = self._active_target_entry
        if entry and entry.get("stable_poses"):
            poses = entry["stable_poses"]
            choices = (torch.randint(len(poses), (len(ids),), device=self.device)
                       if self.cfg.enable_random else torch.zeros(len(ids), dtype=torch.long, device=self.device))
            q = torch.tensor([p["quat_wxyz"] for p in poses], device=self.device)[choices][:, [1, 2, 3, 0]]
            z = torch.tensor([p["z"] for p in poses], device=self.device)[choices]
            yaw = ((torch.rand(len(ids), device=self.device) * 2 - 1) * torch.pi
                   if self.cfg.enable_random else torch.zeros(len(ids), device=self.device))
            zeros = torch.zeros_like(yaw)
            pose = self.target.data.root_link_pose_w.torch[ids].clone()
            pose[:, 3:] = quat_mul(quat_from_euler_xyz(zeros, zeros, yaw), q)
            pose[:, 2] = self.scene.env_origins[ids, 2] + self.cfg.a2d_table_height_world + z + 0.003
            self.target.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            self.target.write_root_velocity_to_sim_index(root_velocity=torch.zeros((len(ids), 6), device=self.device), env_ids=ids)
            self._stable_pose_index_by_env.update(zip(map(int, env_ids), choices.cpu().tolist()))
        self.arm2_targets[ids] = self.robot.data.joint_pos.torch[ids][:, self.joints["arm2"]]
        self._pose_active[ids] = False
        self._pose_envs.difference_update(env_ids)
        self.ik.reset(ids)
        self.scene.write_data_to_sim()
        self.sim.forward()

    def set_actions(self, actions, env_ids):
        ids = self._ids(env_ids)
        values = torch.as_tensor(actions, device=self.device, dtype=torch.float32).reshape(len(ids), 28)
        for key, targets in (("waist", values[:, :2]), ("arms", values[:, 2:16]),
                             ("left_all", expand_active_hand_targets(values[:, 16:22])),
                             ("right_all", expand_active_hand_targets(values[:, 22:28]))):
            self.robot.set_joint_position_target_index(target=targets, joint_ids=self.joints[key], env_ids=ids)
        self.arm2_targets[ids] = values[:, 9:16]
        self._pose_active[ids] = False
        self._pose_envs.difference_update(env_ids)

    def physics_tick(self, *, render_cameras=False, render_viewport=False):
        if self._pose_envs:
            # Native IK runs every physics step. Other environments may still
            # be executing cuRobo joint trajectories in the same scene.
            self.ik.apply_actions()
            pose_targets = self.robot.actuators.target_command.position.torch[:, self.joints["arm2"]]
            self.arm2_targets[self._pose_active] = pose_targets[self._pose_active]
            self.robot.set_joint_position_target_index(target=self.arm2_targets, joint_ids=self.joints["arm2"])
        self.scene.write_data_to_sim()
        self.sim.step(render=render_cameras or render_viewport)
        self.scene.update(dt=self.env.physics_dt)

    def set_grasp_targets(self, requests):
        if not self.cfg.enable_grasp_pose_ik:
            raise RuntimeError("Pose IK is disabled for this collection run")
        ids = self._ids(list(requests))
        root = self.robot.data.root_link_pose_w.torch[ids]
        requested = torch.as_tensor(np.stack([v[0] for v in requests.values()]), device=self.device, dtype=torch.float32)
        targets = requested[:, [0, 1, 2, 4, 5, 6, 3]]
        target_pos_b, target_quat_b = subtract_frame_transforms(root[:, :3], root[:, 3:], targets[:, :3], targets[:, 3:])
        self._pose_commands[ids] = torch.cat((target_pos_b, target_quat_b), dim=-1)
        self.ik.process_actions(self._pose_commands)
        self._pose_active[ids] = True
        self._pose_envs.update(requests)
        for env_id, (_, hand) in requests.items():
            if hand is not None:
                hand_target = torch.as_tensor(hand, device=self.device, dtype=torch.float32).reshape(1, 6)
                self.robot.set_joint_position_target_index(
                    target=expand_active_hand_targets(hand_target), joint_ids=self.joints["right_all"], env_ids=self._ids([env_id])
                )
        return {env_id: True for env_id in requests}

    def observations(self, env_ids, *, camera_mode=None):
        ids = self._ids(env_ids)
        q = self.robot.data.joint_pos.torch[ids].detach().cpu().numpy()
        limits = self.robot.data.joint_pos_limits.torch[ids].detach().cpu().numpy()
        roots = _recorded_pose(self.robot.data.root_link_pose_w.torch[ids])
        wrists = _recorded_pose(self.robot.data.body_link_pose_w.torch[ids, self.wrist_id])
        eefs = _recorded_pose(self.robot.data.body_link_pose_w.torch[ids, self.eef_id])
        targets = self.arm2_targets[ids].detach().cpu().numpy()
        camera_data = {}
        if camera_mode and self._has_robot_cameras:
            for camera, suffix in (("head_camera", "head"), ("wrist_camera_right", "right_hand")):
                outputs = self.scene[camera].data.output
                camera_data[f"rgb_{suffix}"] = outputs["rgb"][ids].detach().cpu().numpy()
                if camera_mode == "rgbd":
                    camera_data[f"depth_{suffix}"] = outputs["depth"][ids].detach().cpu().numpy()
        result = {}
        for row, env_id in enumerate(env_ids):
            obs = {
                "waist_joints_states": q[row, self.joints["waist"]].copy(),
                "arm_joints_states": q[row, self.joints["arms"]].copy(),
                "arm_joint_limits_lower": limits[row, self.joints["arms"], 0].copy(),
                "arm_joint_limits_upper": limits[row, self.joints["arms"], 1].copy(),
                "arm2_joints_target": targets[row].copy(),
                "hand_left_joints_states": q[row, self.joints["left"]].copy(),
                "hand_right_joints_states": q[row, self.joints["right"]].copy(),
                "hand_left_all_joints_states": q[row, self.joints["left_all"]].copy(),
                "hand_right_all_joints_states": q[row, self.joints["right_all"]].copy(),
                "robot_root_pose_world": roots[row], "right_wrist_pose_world": wrists[row],
                "wrist_pose_world": wrists[row], "arm2_eef_pose_world": eefs[row],
            }
            obs["hand_joints_states"] = obs["hand_right_joints_states"]
            obs["hand_all_joints_states"] = obs["hand_right_all_joints_states"]
            obs.update({key: value[row].copy() for key, value in camera_data.items()})
            result[int(env_id)] = obs
        return result

    def object_poses(self, env_ids):
        poses = _recorded_pose(self.target.data.root_link_pose_w.torch[self._ids(env_ids)])
        return dict(zip(map(int, env_ids), poses))

    def gt_data(self, env_id=0):
        data = build_hand_env_gt_data(
            self.scene, robot_prim_path=self.robot.cfg.prim_path,
            active_hand_joint_names=RIGHT_HAND_ACTIVE_JOINTS,
            pose_only=False, target_name="object1", env_id=env_id,
        )
        for key in ("poses", "point_clouds", "vertices", "faces"):
            data[key]["target"] = data[key]["object1"]
        for target, reference, scale in HAND_MIMIC_SPECS:
            data.setdefault("hand_joint_mimic_reference_joints", {}).setdefault(target, reference)
            data.setdefault("hand_joint_mimic_reference_axes", {}).setdefault(target, "axis")
            data.setdefault("hand_joint_mimic_target_axes", {}).setdefault(target, "axis")
            data.setdefault("hand_joint_mimic_gearing", {}).setdefault(target, -scale)
            data.setdefault("hand_joint_mimic_offsets", {}).setdefault(target, 0.0)
        data["poses"]["table_top"] = np.asarray([0, 0, self.cfg.a2d_table_height_world, 1, 0, 0, 0], dtype=np.float32)
        if self._active_target_entry:
            data["active_target"] = self._active_target_entry
        return data
