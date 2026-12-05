"""Hand proxy geometry for rejecting grasps that intersect the table."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dexgrasplab.kinematics.hand_tf_ry2 import pose7_to_transform


def _normalize(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm <= eps:
        return np.zeros(3, dtype=np.float64)
    return vector / norm


def _transform_point(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
    point = np.asarray(point, dtype=np.float64).reshape(3)
    return transform[:3, :3] @ point + transform[:3, 3]


@dataclass(frozen=True)
class ProxySphere:
    center_root: np.ndarray
    radius_m: float


class HandProxyCollisionChecker:


    def _sample_segment_spheres_root(
        self,
        p0_root: np.ndarray,
        p1_root: np.ndarray,
        radius_m: float,
    ) -> list[ProxySphere]:
        p0_root = np.asarray(p0_root, dtype=np.float64).reshape(3)
        p1_root = np.asarray(p1_root, dtype=np.float64).reshape(3)
        length = float(np.linalg.norm(p1_root - p0_root))
        step = max(0.75 * float(radius_m), 1e-4)
        count = max(2, int(np.ceil(length / step)) + 1)

        spheres_root = []
        for alpha in np.linspace(0.0, 1.0, count):
            center_root = (1.0 - alpha) * p0_root + alpha * p1_root
            spheres_root.append(
                ProxySphere(center_root, float(radius_m))
            )

        return spheres_root

    def _build_proxy_spheres_root(self, result) -> list[ProxySphere]:
        thumb_tip_root = np.asarray(result.thumb_tip_position_root, dtype=np.float64).reshape(3)
        middle_tip_root = np.asarray(result.middle_tip_position_root, dtype=np.float64).reshape(3)
        grasp_center_root = np.asarray(result.grasp_center_root, dtype=np.float64).reshape(3)
        closing_axis_root = _normalize(result.closing_axis_root)
        approach_axis_root = _normalize(result.approach_axis_root)
        side_axis_root = _normalize(result.side_axis_root)

        width = float(np.linalg.norm(middle_tip_root - thumb_tip_root))
        jaw_depth = float(np.clip(0.9 * width, 0.012, 0.030))
        palm_offset = float(0.4 * jaw_depth)
        stem_length = float(0.9 * jaw_depth)
        base_radius = float(np.clip(0.14 * width, 0.005, 0.009))
        tip_radius = float(np.clip(0.08 * width, 0.0035, 0.0055))
        tip_recess = float(np.clip(0.15 * jaw_depth, 0.003, 0.006))

        thumb_tip_guard_root = thumb_tip_root - tip_recess * approach_axis_root
        middle_tip_guard_root = middle_tip_root - tip_recess * approach_axis_root
        thumb_back_root = thumb_tip_root - jaw_depth * approach_axis_root
        middle_back_root = middle_tip_root - jaw_depth * approach_axis_root
        palm_center_root = grasp_center_root - (jaw_depth + palm_offset) * approach_axis_root
        palm_left_root = palm_center_root - 0.50 * width * closing_axis_root
        palm_right_root = palm_center_root + 0.50 * width * closing_axis_root
        stem_back_root = palm_center_root - stem_length * approach_axis_root
        palm_upper_root = palm_center_root + 0.25 * width * side_axis_root

        spheres_root = []
        spheres_root.extend(
            self._sample_segment_spheres_root(
                stem_back_root,
                palm_center_root,
                1.0 * base_radius,
            )
        )
        spheres_root.extend(
            self._sample_segment_spheres_root(
                palm_left_root,
                palm_right_root,
                0.9 * base_radius,
            )
        )
        spheres_root.extend(
            self._sample_segment_spheres_root(
                palm_center_root,
                palm_upper_root,
                0.8 * base_radius,
            )
        )
        spheres_root.extend(
            self._sample_segment_spheres_root(
                thumb_tip_guard_root,
                thumb_back_root,
                tip_radius,
            )
        )
        spheres_root.extend(
            self._sample_segment_spheres_root(
                middle_tip_guard_root,
                middle_back_root,
                tip_radius,
            )
        )
        spheres_root.extend(
            self._sample_segment_spheres_root(
                palm_left_root,
                thumb_back_root,
                0.8 * base_radius,
            )
        )
        spheres_root.extend(
            self._sample_segment_spheres_root(
                palm_right_root,
                middle_back_root,
                0.8 * base_radius,
            )
        )

        return spheres_root


    def min_proxy_bottom_z_world(self, result) -> float:
        wrist_pose_world = np.asarray(result.wrist_pose_world, dtype=np.float64).reshape(7)
        wrist_transform_world = pose7_to_transform(wrist_pose_world)
        min_bottom_z = float("inf")
        for sphere in self._build_proxy_spheres_root(result):
            center_world = _transform_point(wrist_transform_world, sphere.center_root)
            min_bottom_z = min(min_bottom_z, float(center_world[2]) - float(sphere.radius_m))
        return min_bottom_z
