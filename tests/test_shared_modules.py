"""Contracts shared by collection geometry and episode readers."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import h5py
import numpy as np

from dexgrasplab.data.episodes import read_episode, increasing_physics_rows
from workflows.a2d_curobo.geometry import (
    _pose_error,
    _pose_from_transform,
    _world_pose_to_robot_root,
    _robot_root_pose_to_world,
)
from workflows.a2d_curobo.hand_targets import planned_close_target_for_joint
from workflows.a2d_curobo.candidates import _select_sampler_candidates
from workflows.a2d_curobo.recording import _stack_camera_frames


class GeometryTests(unittest.TestCase):
    def test_diversity_selection_completes_after_unique_pairs_are_exhausted(self):
        candidates = [
            SimpleNamespace(pair_attempt=1, angle_deg=90.0, quality_score=3.0),
            SimpleNamespace(pair_attempt=2, angle_deg=90.0, quality_score=2.0),
            SimpleNamespace(pair_attempt=1, angle_deg=0.0, quality_score=1.0),
        ]
        selected = _select_sampler_candidates(candidates, 3, "diversity")
        self.assertEqual(len(selected), 3)
        self.assertEqual(len({id(item) for item in selected}), 3)
        self.assertEqual([item.angle_deg for item in selected], [0.0, 90.0, 90.0])

    def test_planning_precision_and_control_precision_remain_explicit(self):
        transform = np.eye(4)
        transform[0, 3] = 1.123456789123
        single = _pose_from_transform(transform)
        double = _pose_from_transform(transform, dtype=np.float64)
        self.assertEqual(single.dtype, np.float32)
        self.assertEqual(double.dtype, np.float64)
        self.assertEqual(double[0], transform[0, 3])
        self.assertNotEqual(float(single[0]), double[0])

    def test_frame_round_trip_and_quaternion_sign(self):
        pose = np.array([0.3, -0.2, 0.6, 1.0, 0.0, 0.0, 0.0])
        root = np.array([1.0, 2.0, 3.0, np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
        recovered = _robot_root_pose_to_world(_world_pose_to_robot_root(pose, root), root)
        np.testing.assert_allclose(recovered, pose, atol=1e-12)
        opposite = pose.copy()
        opposite[3:] *= -1
        position, rotation = _pose_error(pose, opposite)
        self.assertEqual(position, 0.0)
        self.assertLess(rotation, 1e-5)

    def test_close_target_respects_actual_position_and_joint_cap(self):
        names = [f"hand2_joint_link_{index}_1" for index in range(1, 6)] + ["hand2_joint_link_1_2"]
        planned = np.zeros(6)
        actual = np.zeros(6)
        actual[2] = 0.7
        self.assertEqual(
            planned_close_target_for_joint(names, planned, actual, names[2], 0.1),
            (2, float(np.float32(0.7))),
        )
        _, target = planned_close_target_for_joint(names, planned, actual, names[2], 10.0)
        self.assertLessEqual(target, 1.571)
        self.assertIsNone(planned_close_target_for_joint(names, planned, actual, "absent", 0.0))


class EpisodeReaderTests(unittest.TestCase):
    def test_recorded_camera_frames_keep_trajectory_alignment(self):
        frames = [np.zeros((2, 3, 3), dtype=np.uint8), np.ones((2, 3, 3), dtype=np.uint8)]
        np.testing.assert_array_equal(_stack_camera_frames(frames, 2), np.stack(frames))
        self.assertIsNone(_stack_camera_frames([], 2))
        with self.assertRaises(ValueError):
            _stack_camera_frames(frames, 3)
        with self.assertRaises(ValueError):
            _stack_camera_frames([frames[0], np.zeros((1, 3, 3), dtype=np.uint8)], 2)

    def test_current_and_legacy_layouts_keep_actions_and_frame_ids(self):
        with TemporaryDirectory() as directory:
            arm = np.arange(28, dtype=np.float32).reshape(4, 7)
            hand = np.arange(44, dtype=np.float32).reshape(4, 11)
            for layout in ("trajectory", "robots/robot"):
                path = Path(directory) / (layout.replace("/", "_") + ".hdf5")
                with h5py.File(path, "w") as handle:
                    group = handle.create_group(layout)
                    group["arm2_pos"] = arm
                    group["hand2_pos"] = hand
                    group["arm2_pos_target"] = arm + 1
                    group["hand2_pos_target"] = hand + 2
                    group["physics_frame_id"] = [2, 2, 6, 7]
                    group.create_dataset(
                        "phase",
                        data=["pregrasp", "grasp-servo", "close", "lift"],
                        dtype=h5py.string_dtype(),
                    )
                    group.create_dataset("cameras/keys", data=[], dtype=h5py.string_dtype())
                episode = read_episode(path)
                np.testing.assert_array_equal(
                    episode.joint_targets("executed"), np.concatenate((arm, hand[:, :6]), axis=1)
                )
                np.testing.assert_array_equal(
                    episode.joint_targets("target"),
                    np.concatenate((arm + 1, hand[:, :6] + 2), axis=1),
                )
                self.assertEqual(
                    episode.phases.tolist(), ["pregrasp", "grasp-servo", "close", "lift"]
                )
                self.assertEqual(episode.physics_frame_ids.tolist(), [2, 2, 6, 7])
                self.assertEqual(
                    increasing_physics_rows(episode.physics_frame_ids).tolist(),
                    [True, False, True, True],
                )
                self.assertEqual(episode.camera_keys.size, 0)

    def test_missing_camera_metadata_is_distinct_from_no_cameras(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episode.hdf5"
            with h5py.File(path, "w") as handle:
                handle["trajectory/arm2_pos"] = np.zeros((1, 7))
                handle["trajectory/hand2_pos"] = np.zeros((1, 6))
            episode = read_episode(path)
            self.assertIsNone(episode.camera_keys)
            with self.assertRaises(KeyError):
                episode.joint_targets("target")


if __name__ == "__main__":
    unittest.main()
