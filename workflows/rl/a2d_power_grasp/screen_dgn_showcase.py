"""Screen all DGN training objects for strict single-episode V30 Power grasps."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models/v30"
    / "checkpoints/agent_5000.pt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/dgn_v30_showcase_screen_20261205/results.json"

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
parser.add_argument("--steps", type=int, default=135)
add_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0], *hydra_args]


import gymnasium as gym
import torch
import yaml

from isaaclab import sim as sim_utils
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.hydra import resolve_task_config

import isaaclab_tasks  # noqa: F401
import dexgrasplab  # noqa: F401
from dexgrasplab.rl.common.constants import FINGERTIP_SENSOR_NAMES
from dexgrasplab.rl.common.multi_object_spawner import EnvIndexedMultiAssetCfg
from dexgrasplab.rl.common.observations import filtered_force_vectors_w
from dexgrasplab.rl.v30.data import OBJECT_ORDER
from tanh_policy import TanhRunner


def main(env_cfg, agent_cfg) -> None:
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    saved_cfg = checkpoint.parents[1] / "params/agent.yaml"
    agent_cfg = yaml.safe_load(saved_cfg.read_text(encoding="utf-8"))
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"]["write_interval"] = 0
    agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    agent_cfg["agent"]["experiment"]["wandb"] = False

    data_dir = PROJECT_ROOT / "src/dexgrasplab/rl/data"
    manifest = json.loads((data_dir / "dgn_train_manifest.json").read_text(encoding="utf-8"))
    source_pool = json.loads((data_dir / "dgn_a10_train_pool.json").read_text(encoding="utf-8"))
    manifest_items = manifest["train_objects"]
    item_by_id = {item["id"]: item for item in manifest_items}
    records = []
    selected_entries = []
    for item in manifest_items:
        object_id = item["id"]
        candidates = [
            entry for entry in source_pool["entries"]
            if entry["object_id"] == object_id and 2 in entry.get("compatible_grasp_types", ())
        ]
        if not candidates:
            raise RuntimeError(f"No Power-compatible seed for {object_id}")
        for seed_index, candidate in enumerate(candidates):
            alias = f"{object_id}__power{seed_index:02d}"
            entry = dict(candidate)
            entry["object_id"] = alias
            entry["compatible_grasp_types"] = [0, 1, 2]
            selected_entries.append(entry)
            records.append({"alias": alias, "seed_index": seed_index, "item": item, "entry": candidate})
    object_ids = tuple(record["alias"] for record in records)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    pool_path = output.parent / "screen_pool.json"
    pool_path.write_text(json.dumps({"version": 1, "entries": selected_entries}, indent=2) + "\n")

    asset_by_id = dict(zip(OBJECT_ORDER, env_cfg.scene.target.spawn.assets_cfg))
    env_cfg.scene.target.spawn = EnvIndexedMultiAssetCfg(
        assets_cfg=[
            asset_by_id[record["item"]["id"]].replace(mass_props=sim_utils.MassPropertiesCfg(mass=0.05))
            for record in records
        ]
    )
    env_cfg.scene.num_envs = len(records)
    env_cfg.scene.replicate_physics = False
    env_cfg.sim.physics.gpu_collision_stack_size = 2147483648
    env_cfg.actions.hand.reset_pool_path = str(pool_path)
    reset = env_cfg.events.reset_from_grasp_pool.params
    reset["pool_path"] = str(pool_path)
    reset["object_order"] = object_ids
    reset["mass_levels_kg"] = (0.05,)
    reset["fixed_grasp_type"] = 2
    reset["object_position_perturbation_m"] = 0.0
    reset["object_yaw_perturbation_rad"] = 0.0
    reset["deterministic_seed_cycle"] = True

    with launch_simulation(env_cfg, args):
        env = gym.make("Isaac-A2D-Grasp-V30-v0", cfg=env_cfg)
        base = env.unwrapped
        wrapped = SkrlVecEnvWrapper(env, ml_framework="torch")
        runner = TanhRunner(wrapped, agent_cfg)
        runner.agent.load(str(checkpoint))
        runner.agent.enable_training_mode(False, apply_to_models=True)
        observations, _ = wrapped.reset()
        object_start = base._a2d_object_spawn_pos_w.clone()
        count = len(records)
        active = torch.ones(count, dtype=torch.bool, device=base.device)
        failed = torch.zeros_like(active)
        max_lift = torch.zeros(count, device=base.device)
        last_lift = torch.zeros(count, device=base.device)
        last_contact_count = torch.zeros(count, dtype=torch.long, device=base.device)
        valid_hold = torch.zeros_like(last_contact_count)
        max_valid_hold = torch.zeros_like(last_contact_count)

        with torch.inference_mode():
            for _ in range(int(args.steps)):
                outputs = runner.agent.act(observations, wrapped.state(), timestep=0, timesteps=0)
                actions = outputs[-1].get("mean_actions", outputs[0]).tanh()
                observations, _, terminated, truncated, _ = wrapped.step(actions)
                lift = base.scene["target"].data.root_pos_w[:, 2] - object_start[:, 2]
                done = torch.logical_or(terminated, truncated).reshape(-1)
                invalid = ~torch.isfinite(lift) | (lift.abs() > 0.25)
                newly_finished = active & (done | invalid)
                success = base.termination_manager.get_term("success")
                failed |= newly_finished & (~success | invalid)
                still_active = active & ~newly_finished
                active &= ~newly_finished
                max_lift = torch.where(still_active, torch.maximum(max_lift, lift), max_lift)
                last_lift = torch.where(still_active, lift, last_lift)
                force = torch.linalg.norm(filtered_force_vectors_w(base, FINGERTIP_SENSOR_NAMES), dim=-1)
                contact_count = (force >= 0.5).sum(dim=-1)
                last_contact_count = torch.where(still_active, contact_count, last_contact_count)
                valid_now = still_active & (lift >= 0.04) & (contact_count >= 4)
                valid_hold = torch.where(valid_now, valid_hold + 1, torch.zeros_like(valid_hold))
                max_valid_hold = torch.maximum(max_valid_hold, valid_hold)
        env.close()

        results = []
        for index, record in enumerate(records):
            item = record["item"]
            result = {
                "object_id": item["id"],
                "alias": record["alias"],
                "seed_index": record["seed_index"],
                "source_episode": record["entry"].get("source_episode"),
                "name": item["name"],
                "category": item["category"],
                "geometry_class": item["geometry_class"],
                "maximum_lift_m": float(max_lift[index]),
                "final_lift_m": float(last_lift[index]),
                "final_contact_fingers": int(last_contact_count[index]),
                "maximum_strict_hold_steps": int(max_valid_hold[index]),
                "first_episode_failed": bool(failed[index]),
            }
            result["strict_success"] = (
                not result["first_episode_failed"]
                and result["final_lift_m"] >= 0.04
                and result["final_contact_fingers"] >= 4
                and result["maximum_strict_hold_steps"] >= 15
            )
            results.append(result)
        output.write_text(json.dumps({
            "checkpoint": str(checkpoint),
            "mass_kg": 0.05,
            "grasp_type": "power",
            "results": results,
        }, indent=2) + "\n")
        success_by_family = Counter(
            result["geometry_class"] for result in results if result["strict_success"]
        )
        print(f"STRICT_SUCCESS {sum(result['strict_success'] for result in results)}/{len(results)}")
        print("STRICT_BY_FAMILY", dict(success_by_family))
        print(f"WROTE {output}")


if __name__ == "__main__":
    env_cfg, agent_cfg = resolve_task_config("Isaac-A2D-Grasp-V30-v0", "skrl_cfg_entry_point")
    main(env_cfg, agent_cfg)
