"""CPU checks for the collector's control profile and per-tick scheduling.

Run from the repository root after installing the project:
    python -m unittest discover -s tests -v
"""

from concurrent.futures import Future
from dataclasses import FrozenInstanceError, asdict
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from workflows.a2d_curobo import config
from workflows.a2d_curobo import inprocess_collection as collection
from workflows.a2d_curobo.control import TickCommand
from workflows.a2d_curobo.sampling_process import SamplingResult
from workflows.a2d_curobo import planning_process
from workflows.a2d_curobo.types import CollectorEnvState


class ControlProfileTests(unittest.TestCase):
    def test_active_profile_matches_validated_run(self):
        fixture = Path(__file__).parent / "fixtures" / "collection_control_profile.json"
        expected = json.loads(fixture.read_text())
        actual = json.loads(json.dumps(asdict(config.build_collection_settings())))
        self.assertEqual(actual, expected)

    def test_profiles_are_independent_and_defaults_stay_unchanged(self):
        defaults = config.build_collection_settings()
        first = config.build_collection_settings()
        second = config.build_collection_settings()
        self.assertEqual(first, second)
        self.assertIsNot(first.hand, second.hand)
        self.assertEqual(
            defaults, config.build_collection_settings()
        )
        with self.assertRaises(FrozenInstanceError):
            first.hand.guarded_main_close_step_rad = 99


class CollectionLifecycleTests(unittest.TestCase):
    def state(self, env_id, phase, counters=None):
        collector = CollectorEnvState(
            env_id=env_id,
            object_name="",
            candidate_pairs=256,
            batch_size=64,
            output_dir=Path("/unused"),
        )
        return collection.InprocessEnvState(
            collector=collector,
            phase=phase,
            counters=counters or collection.CollectionCounters(),
        )

    def test_sampling_result_advances_only_its_environment(self):
        runner = collection._CollectionRunner.__new__(collection._CollectionRunner)
        first = self.state(0, collection.SAMPLING)
        second = self.state(1, collection.EXECUTING)
        future = Future()
        candidates = [object()]
        future.set_result(SamplingResult(0, candidates, 7))
        task = SimpleNamespace(pair_start_index=10)
        runner.sampling_futures = {future: (first, task, 0)}
        runner.sampling_consecutive_failures = 1
        self.assertFalse(runner._poll_sampling())
        self.assertEqual(first.phase, collection.WAITING_PLAN)
        self.assertIs(first.collector.sampled_candidates, candidates)
        self.assertEqual(second.phase, collection.EXECUTING)
        self.assertEqual(runner.sampling_consecutive_failures, 0)

    def test_sampling_task_keeps_geometry_and_resolved_backoff(self):
        state = self.state(2, collection.READY_SAMPLE)
        state.collector.scene = SimpleNamespace(
            object_pose_world=np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]),
            open_hand_qpos6=np.zeros(6),
            table_height_world=0.5,
        )
        task = collection._sampling_task(state)
        self.assertEqual(task.env_id, 2)
        self.assertEqual(task.pair_start_index, 0)
        self.assertEqual(task.pair_count, 256)
        self.assertEqual(task.selection_mode, "quality")
        self.assertEqual(
            task.pregrasp_backoff_m, state.collector.settings.execution.pregrasp_backoff_m
        )
        self.assertEqual(task.approach_angles_rad, tuple(config.APPROACH_ANGLES_RAD))

    def test_planning_groups_compatible_table_heights_and_respects_batch_limit(self):
        tasks = tuple(
            planning_process.PlanningEnvInput(
                env_id=index,
                observation={},
                joint_order=(),
                table_height_world=height,
                object_bbox_world=np.zeros((2, 3)),
                sampled_candidates=[],
            )
            for index, height in enumerate((0.5000001, 0.5000002, 0.5000003, 0.55))
        )
        batches = []

        def select(solver, states, **kwargs):
            batches.append([state.env_id for state in states])
            return {state.env_id: [] for state in states}

        with patch.object(planning_process, "_SOLVER", object()), patch(
            "workflows.a2d_curobo.planning._select_pregrasp_candidates_multi_env",
            side_effect=select,
        ), patch("builtins.print"):
            result = planning_process.plan_candidates(
                planning_process.PlanningTask(tasks, 2, False)
            )
        self.assertEqual(batches, [[0, 1], [2], [3]])
        self.assertEqual(set(result.planned_by_env), {0, 1, 2, 3})

    def test_sampling_failure_retries_same_task_once(self):
        runner = collection._CollectionRunner.__new__(collection._CollectionRunner)
        state = self.state(0, collection.SAMPLING)
        task = object()
        future = Future()
        future.set_exception(ValueError("sampling failure"))
        runner.sampling_futures = {future: (state, task, 0)}
        runner.restart_sampling_pool = Mock()
        self.assertTrue(runner._poll_sampling())
        retry = runner.restart_sampling_pool.call_args.args[2]
        self.assertEqual(retry, [(state, task, 1)])

        repeated = Future()
        repeated.set_exception(ValueError("sampling failure"))
        runner.sampling_futures = {repeated: (state, task, 1)}
        runner.log_path = Path("/unused/run.log")
        with patch("builtins.print"), self.assertRaises(collection.CollectionConfigError):
            runner._poll_sampling()

    def test_batch_advances_one_physics_tick_and_stamps_observations(self):
        runner = collection._CollectionRunner.__new__(collection._CollectionRunner)
        states = [
            self.state(0, collection.EXECUTING),
            self.state(1, collection.SETTLING),
        ]
        runner.states = states
        runner.args = SimpleNamespace(record_cameras=True, camera_mode="rgbd")
        runner.render_gui = False
        runner.tick_count = 12
        runner.status_tick_count = 4
        runner.pose_request_ticks = 4
        runner.base_env = Mock()
        runner.base_env.observations.return_value = {0: {"wrist_pose_world": np.zeros(7)}}
        command = TickCommand(env_id=0, action=np.arange(28), observe_after_tick=True)
        with patch.object(collection, "_prepare_control_command", side_effect=[command, None]):
            commands, observations = runner._advance_physics()
        runner.base_env.physics_tick.assert_called_once_with(
            render_cameras=True, render_viewport=False
        )
        runner.base_env.reset_envs.assert_not_called()
        np.testing.assert_array_equal(
            runner.base_env.set_actions.call_args.args[0], np.arange(28)[None, :]
        )
        self.assertEqual(runner.base_env.set_actions.call_args.args[1], [0])
        self.assertIs(commands[0], command)
        self.assertEqual(observations[0]["collection_physics_tick_id"].tolist(), [13])
        self.assertEqual(runner.tick_count, 13)

    def test_failure_accounting_is_local_to_a_run(self):
        first = self.state(0, collection.EXECUTING)
        second = self.state(0, collection.EXECUTING)
        collection._route_reset(first, "lift below success threshold")
        self.assertEqual(first.phase, collection.RESET_PENDING)
        self.assertEqual(first.counters.execution_failures, 1)
        self.assertEqual(first.counters.failures["lift_low"], 1)
        self.assertEqual(second.counters.execution_failures, 0)
        self.assertFalse(second.counters.failures)


if __name__ == "__main__":
    unittest.main()
