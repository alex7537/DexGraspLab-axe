"""Placo-based pinch IK solver for RuiYan right dexterous hand.

Solves hand width and builds wrist poses for sampled contact pairs.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

_PROJECT_ROOT = Path(__file__).resolve().parents[3]

import numpy as np
import placo

from dexgrasplab.kinematics.robot_config import (
    HAND_URDF_RELATIVE_PATH,
    HandIKConfig,
    RIGHT_HAND_IK,
)

from dexgrasplab.kinematics.hand_kinematics import HandKinematics
from dexgrasplab.kinematics.antipodal_sampler import AntipodalContactPair
from dexgrasplab.kinematics.grasp_geometry import (
    FiveFingerPoseResult,
    _normalize,
    _link_point_with_local_offset,
    _project_axis_to_plane,
    _choose_reference_axis_not_parallel,
    _rodrigues_rotation,
    _rotation_matrix_to_quat_wxyz,
    _build_grasp_rotation_matrix,
)

_DEFAULT_URDF = _PROJECT_ROOT / HAND_URDF_RELATIVE_PATH


@dataclass(frozen=True)
class _WidthIkSolution:
    target_width: float
    active_joint_values: dict[str, float]
    full_joint_values: dict[str, float]
    thumb_tip_root: np.ndarray
    middle_tip_root: np.ndarray
    matched_width: float
    grasp_center_root: np.ndarray
    closing_axis_root: np.ndarray
    approach_axis_root: np.ndarray
    side_axis_root: np.ndarray
    palm_normal_root: np.ndarray


class PlacoHandIKSolver:
    THUMB_ABD_JOINT = RIGHT_HAND_IK.thumb_abd_joint
    THUMB_FLEX_JOINT = RIGHT_HAND_IK.thumb_flex_joint
    MIDDLE_FLEX_JOINT = RIGHT_HAND_IK.middle_flex_joint
    THUMB_FLEX_MAX_RAD = float(np.deg2rad(13.0))

    THUMB_TIP_LINK = RIGHT_HAND_IK.thumb_tip_link
    MIDDLE_TIP_LINK = RIGHT_HAND_IK.middle_tip_link

    THUMB_TIP_OFFSET_LOCAL: np.ndarray = np.asarray(RIGHT_HAND_IK.thumb_tip_offset_local, dtype=np.float64)
    MIDDLE_TIP_OFFSET_LOCAL: np.ndarray = np.asarray(RIGHT_HAND_IK.middle_tip_offset_local, dtype=np.float64)

    PALM_ANCHOR_JOINT_NAMES = list(RIGHT_HAND_IK.palm_anchor_joint_names)

    def __init__(
        self,
        hand_kinematics: HandKinematics,
        urdf_path: str | Path | None = None,
        tip_distance_min: float = 0.015,
        tip_distance_max: float = 0.14,
        max_iter: int = 50,
        convergence_tol: float = 5e-4,
        *,
        hand_config: HandIKConfig = RIGHT_HAND_IK,
    ) -> None:
        self.hand_kinematics = hand_kinematics
        self.THUMB_ABD_JOINT = hand_config.thumb_abd_joint
        self.THUMB_FLEX_JOINT = hand_config.thumb_flex_joint
        self.MIDDLE_FLEX_JOINT = hand_config.middle_flex_joint
        self.THUMB_TIP_LINK = hand_config.thumb_tip_link
        self.MIDDLE_TIP_LINK = hand_config.middle_tip_link
        self.THUMB_TIP_OFFSET_LOCAL = np.asarray(hand_config.thumb_tip_offset_local, dtype=np.float64)
        self.MIDDLE_TIP_OFFSET_LOCAL = np.asarray(hand_config.middle_tip_offset_local, dtype=np.float64)
        self.PALM_ANCHOR_JOINT_NAMES = list(hand_config.palm_anchor_joint_names)
        self.max_iter = int(max_iter)
        self.convergence_tol = float(convergence_tol)

        self.table = {
            "d_tip": np.array([[tip_distance_min, tip_distance_max]], dtype=np.float64)
        }

        resolved_urdf = Path(urdf_path) if urdf_path is not None else _DEFAULT_URDF
        self._robot = placo.RobotWrapper(str(resolved_urdf))
        self._robot_joint_names = set(self._robot.joint_names())
        self._ik = placo.KinematicsSolver(self._robot)

        self._thumb_task = self._ik.add_position_task(self.THUMB_TIP_LINK, np.zeros(3))
        self._thumb_task.configure("thumb_tip", "soft", 1.0)

        self._middle_task = self._ik.add_position_task(self.MIDDLE_TIP_LINK, np.zeros(3))
        self._middle_task.configure("middle_tip", "soft", 1.0)
        self._width_solve_lock = threading.Lock()
        self._cached_width_key: int | None = None
        self._cached_width_solution: _WidthIkSolution | None = None

    def _sync_passive_joints(self) -> None:
        """Project Placo's passive joints onto the mimic values implied by gt_data.

        Called after each ik.solve() so the FK state used by the next iteration
        respects the mimic constraint rather than Placo's unconstrained update.
        """
        for target_joint_name, reference_joint_name in self.hand_kinematics.mimic_reference_joints.items():
            if target_joint_name not in self._robot_joint_names:
                continue
            if reference_joint_name not in self._robot_joint_names:
                continue

            reference_value = float(self._robot.get_joint(reference_joint_name))
            gearing = float(self.hand_kinematics.mimic_gearing[target_joint_name])
            offset = float(self.hand_kinematics.mimic_offsets[target_joint_name])
            self._robot.set_joint(target_joint_name, -(gearing * reference_value + offset))

    def _reset_joints(self) -> None:
        self._robot.set_joint(self.THUMB_ABD_JOINT, float(np.deg2rad(101.0)))
        self._robot.set_joint(self.THUMB_FLEX_JOINT, self.THUMB_FLEX_MAX_RAD)
        self._robot.set_joint(self.MIDDLE_FLEX_JOINT, float(np.deg2rad(30.0)))
        self._sync_passive_joints()
        self._robot.update_kinematics()

    def _tip_position(self, link_name: str, offset_local: np.ndarray) -> np.ndarray:
        T = self._robot.get_T_world_frame(link_name)
        return T[:3, :3] @ offset_local + T[:3, 3]

    def _run_ik(self, target_width: float) -> dict[str, float]:
        self._reset_joints()
        self._robot.update_kinematics()

        # Fix targets from the neutral-config axis/center once before the loop.
        # Updating targets every iteration causes drift when the overshoot is small.
        thumb_pos_0 = self._tip_position(self.THUMB_TIP_LINK, self.THUMB_TIP_OFFSET_LOCAL)
        middle_pos_0 = self._tip_position(self.MIDDLE_TIP_LINK, self.MIDDLE_TIP_OFFSET_LOCAL)
        diff_0 = middle_pos_0 - thumb_pos_0
        dist_0 = float(np.linalg.norm(diff_0))
        axis_0 = diff_0 / dist_0 if dist_0 > 1e-8 else np.array([1.0, 0.0, 0.0])
        center_0 = 0.5 * (thumb_pos_0 + middle_pos_0)
        self._thumb_task.target_world = (center_0 - 0.5 * target_width * axis_0).reshape(3)
        self._middle_task.target_world = (center_0 + 0.5 * target_width * axis_0).reshape(3)

        prev_dist: float | None = None
        for _ in range(self.max_iter):
            thumb_flex_val = np.clip(
                float(self._robot.get_joint(self.THUMB_FLEX_JOINT)),
                0.0,
                self.THUMB_FLEX_MAX_RAD,
            )
            self._robot.set_joint(self.THUMB_FLEX_JOINT, thumb_flex_val)
            self._sync_passive_joints()
            self._robot.update_kinematics()
            thumb_pos = self._tip_position(self.THUMB_TIP_LINK, self.THUMB_TIP_OFFSET_LOCAL)
            middle_pos = self._tip_position(self.MIDDLE_TIP_LINK, self.MIDDLE_TIP_OFFSET_LOCAL)
            dist = float(np.linalg.norm(middle_pos - thumb_pos))

            if abs(dist - target_width) < self.convergence_tol:
                break
            if prev_dist is not None and abs(dist - prev_dist) < 1e-6:
                break
            prev_dist = dist

            self._ik.solve(True)
            abd_val = np.clip(
                float(self._robot.get_joint(self.THUMB_ABD_JOINT)),
                float(np.deg2rad(95.0)),
                float(np.deg2rad(110.0)),
            )
            thumb_flex_val = np.clip(
                float(self._robot.get_joint(self.THUMB_FLEX_JOINT)),
                0.0,
                self.THUMB_FLEX_MAX_RAD,
            )
            self._robot.set_joint(self.THUMB_ABD_JOINT, abd_val)
            self._robot.set_joint(self.THUMB_FLEX_JOINT, thumb_flex_val)
            self._sync_passive_joints()

        return {j: float(self._robot.get_joint(j)) for j in self.hand_kinematics.active_joint_names}

    def _root_grasp_geometry(
        self,
        fk_result,
        thumb_tip_root: np.ndarray,
        middle_tip_root: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        grasp_center = 0.5 * (thumb_tip_root + middle_tip_root)
        closing_axis = _normalize(middle_tip_root - thumb_tip_root)

        anchors = np.asarray(
            [fk_result.joint_positions[j] for j in self.PALM_ANCHOR_JOINT_NAMES],
            dtype=np.float64,
        )
        palm_center = anchors.mean(axis=0)
        palm_normal = _normalize(np.cross(anchors[1] - anchors[0], anchors[2] - anchors[0]))
        if np.dot(palm_normal, grasp_center - palm_center) < 0.0:
            palm_normal = -palm_normal

        approach_axis = _project_axis_to_plane(palm_normal, closing_axis)
        if np.linalg.norm(approach_axis) < 1e-8:
            approach_axis = _project_axis_to_plane(
                _choose_reference_axis_not_parallel(closing_axis), closing_axis
            )
        side_axis = _normalize(np.cross(approach_axis, closing_axis))
        approach_axis = _normalize(np.cross(closing_axis, side_axis))

        return grasp_center, closing_axis, approach_axis, side_axis, palm_normal

    @staticmethod
    def _width_cache_key(target_width: float) -> int:
        # Width is in meters; 1e-6 keeps cache reuse stable for repeated queries
        # of the same pair while remaining much tighter than any grasp tolerance.
        return int(np.round(float(target_width) * 1e6))

    def _compute_width_geometry(self, target_width: float) -> _WidthIkSolution:
        active_joint_values = self._run_ik(target_width)
        self._robot.update_kinematics()
        full_joint_values = {
            joint_name: 0.0
            for joint_name in self.hand_kinematics.joint_names
        }
        for joint_name in self._robot_joint_names:
            if joint_name in full_joint_values:
                full_joint_values[joint_name] = float(self._robot.get_joint(joint_name))
        fk = self.hand_kinematics.forward_kinematics(full_joint_values)

        thumb_tip_root = _link_point_with_local_offset(
            fk, self.THUMB_TIP_LINK, self.THUMB_TIP_OFFSET_LOCAL
        )
        middle_tip_root = _link_point_with_local_offset(
            fk, self.MIDDLE_TIP_LINK, self.MIDDLE_TIP_OFFSET_LOCAL
        )
        matched_width = float(np.linalg.norm(middle_tip_root - thumb_tip_root))

        (
            grasp_center_root,
            closing_axis_root,
            approach_axis_root,
            side_axis_root,
            palm_normal_root,
        ) = self._root_grasp_geometry(fk, thumb_tip_root, middle_tip_root)

        return _WidthIkSolution(
            target_width=float(target_width),
            active_joint_values=dict(active_joint_values),
            full_joint_values=dict(full_joint_values),
            thumb_tip_root=thumb_tip_root.copy(),
            middle_tip_root=middle_tip_root.copy(),
            matched_width=matched_width,
            grasp_center_root=grasp_center_root.copy(),
            closing_axis_root=closing_axis_root.copy(),
            approach_axis_root=approach_axis_root.copy(),
            side_axis_root=side_axis_root.copy(),
            palm_normal_root=palm_normal_root.copy(),
        )

    def _solve_width_geometry(self, target_width: float) -> _WidthIkSolution:
        with self._width_solve_lock:
            cache_key = self._width_cache_key(target_width)
            if self._cached_width_key == cache_key and self._cached_width_solution is not None:
                return self._cached_width_solution
            width_solution = self._compute_width_geometry(target_width)
            self._cached_width_key = cache_key
            self._cached_width_solution = width_solution
            return width_solution

    def solve_width_geometry_from_antipodal_contact_pair(
        self,
        contact_pair: AntipodalContactPair,
    ) -> _WidthIkSolution:
        thumb_w = np.asarray(contact_pair.p1_world, dtype=np.float64).reshape(3)
        middle_w = np.asarray(contact_pair.p2_world, dtype=np.float64).reshape(3)
        with self._width_solve_lock:
            return self._compute_width_geometry(float(np.linalg.norm(middle_w - thumb_w)))

    def build_pose_result_from_width_geometry(
        self,
        width_solution: _WidthIkSolution,
        contact_pair: AntipodalContactPair,
        approach_angle_rad: float = 0.0,
    ) -> FiveFingerPoseResult:
        return self._build_pose_result(
            width_solution=width_solution,
            thumb_w=np.asarray(contact_pair.p1_world, dtype=np.float64).reshape(3),
            middle_w=np.asarray(contact_pair.p2_world, dtype=np.float64).reshape(3),
            approach_angle_rad=approach_angle_rad,
        )

    def _build_pose_result(
        self,
        width_solution: _WidthIkSolution,
        thumb_w: np.ndarray,
        middle_w: np.ndarray,
        approach_angle_rad: float,
    ) -> FiveFingerPoseResult:
        grasp_center_world = 0.5 * (thumb_w + middle_w)
        closing_axis_world = _normalize(middle_w - thumb_w)

        ref = _choose_reference_axis_not_parallel(closing_axis_world)
        base_approach = _normalize(np.cross(closing_axis_world, ref))
        rot_about_closing = _rodrigues_rotation(closing_axis_world, approach_angle_rad)
        approach_axis_world = _normalize(rot_about_closing @ base_approach)
        side_axis_world = _normalize(np.cross(approach_axis_world, closing_axis_world))
        approach_axis_world = _normalize(np.cross(closing_axis_world, side_axis_world))

        root_grasp_rot = _build_grasp_rotation_matrix(
            width_solution.closing_axis_root,
            width_solution.approach_axis_root,
        )
        world_grasp_rot = _build_grasp_rotation_matrix(
            closing_axis_world,
            approach_axis_world,
        )
        wrist_rot_world = world_grasp_rot @ root_grasp_rot.T
        wrist_pos_world = grasp_center_world - wrist_rot_world @ width_solution.grasp_center_root
        wrist_quat_world = _rotation_matrix_to_quat_wxyz(wrist_rot_world)
        wrist_pose_world = np.concatenate([wrist_pos_world, wrist_quat_world]).astype(np.float64)

        return FiveFingerPoseResult(
            target_tip_distance=width_solution.target_width,
            matched_tip_distance=width_solution.matched_width,
            tip_distance_error=abs(width_solution.target_width - width_solution.matched_width),
            thumb_index=-1,
            middle_index=-1,
            q_thumb_axis=float(
                width_solution.active_joint_values.get(self.THUMB_FLEX_JOINT, 0.0)
            ),
            q_middle_axis=float(
                width_solution.active_joint_values.get(self.MIDDLE_FLEX_JOINT, 0.0)
            ),
            active_joint_values=dict(width_solution.active_joint_values),
            full_joint_values=dict(width_solution.full_joint_values),
            thumb_tip_position_root=width_solution.thumb_tip_root.copy(),
            middle_tip_position_root=width_solution.middle_tip_root.copy(),
            grasp_center_root=width_solution.grasp_center_root.copy(),
            grasp_center_world=grasp_center_world,
            closing_axis_root=width_solution.closing_axis_root.copy(),
            approach_axis_root=width_solution.approach_axis_root.copy(),
            side_axis_root=width_solution.side_axis_root.copy(),
            palm_normal_root=width_solution.palm_normal_root.copy(),
            closing_axis_world=closing_axis_world,
            approach_axis_world=approach_axis_world,
            side_axis_world=side_axis_world,
            wrist_rotation_world=wrist_rot_world,
            wrist_pose_world=wrist_pose_world,
        )

    def build_ordered_hand_qpos(self, active_joint_values: Mapping[str, float]) -> np.ndarray:
        return self.hand_kinematics.joint_state_to_array(
            active_joint_values,
            self.hand_kinematics.active_joint_names,
        )


__all__ = ["PlacoHandIKSolver"]
