"""Run a trained A2D power-grasp skrl checkpoint."""

import argparse
import sys
import time
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[3] / "models/v30/checkpoints/agent_5000.pt"
)
parser = argparse.ArgumentParser(description="Play an A2D power-grasp skrl checkpoint.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", choices=("Isaac-A2D-Grasp-V30-v0",), default="Isaac-A2D-Grasp-V30-v0")
parser.add_argument("--mass", type=float, choices=(0.01, 0.05, 0.15, 0.20), default=0.05)
parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
parser.add_argument("--scripted", action="store_true", default=False)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument("--steps", type=int, default=None)
parser.add_argument("--require-success", action="store_true", default=False)
parser.add_argument("--ignore_overforce", action="store_true", default=False)
parser.add_argument(
    "--grasp_type",
    choices=("random", "power", "pinch", "two_finger", "three_finger"),
    default="random",
)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if not args_cli.scripted and args_cli.checkpoint is None:
    parser.error("--checkpoint is required unless --scripted is used")
sys.argv = [sys.argv[0]] + hydra_args


import gymnasium as gym
import torch
import yaml

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.hydra import resolve_task_config

import isaaclab_tasks  # noqa: F401
import dexgrasplab  # noqa: F401
from dexgrasplab.rl.common.constants import FINGERTIP_SENSOR_NAMES
from dexgrasplab.rl.common.observations import filtered_force_vectors_w
from dexgrasplab.rl.v30.goals import (
    POWER_GRASP,
    THREE_FINGER_PINCH as THREE_FINGER_PINCH_TYPE,
    TWO_FINGER_PINCH as TWO_FINGER_PINCH_TYPE,
)
from tanh_policy import TanhRunner




def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: dict) -> None:
    env_cfg.scene.num_envs = int(args_cli.num_envs)
    env_cfg.events.reset_from_grasp_pool.params["mass_levels_kg"] = (args_cli.mass,)
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.ignore_overforce:
        env_cfg.terminations.excessive_force = None
    fixed_grasp_type = {
        "random": -1,
        "power": POWER_GRASP,
        "pinch": TWO_FINGER_PINCH_TYPE,
        "two_finger": TWO_FINGER_PINCH_TYPE,
        "three_finger": THREE_FINGER_PINCH_TYPE,
    }[args_cli.grasp_type]
    env_cfg.events.reset_from_grasp_pool.params["fixed_grasp_type"] = fixed_grasp_type
    env = gym.make(args_cli.task, cfg=env_cfg)
    base = env.unwrapped
    step_dt = base.step_dt
    wrapped_env = SkrlVecEnvWrapper(env, ml_framework="torch")

    runner = None
    if not args_cli.scripted:
        checkpoint = Path(args_cli.checkpoint).expanduser().resolve(strict=True)
        saved_cfg = checkpoint.parents[1] / "params" / "agent.yaml"
        if saved_cfg.is_file():
            agent_cfg = yaml.safe_load(saved_cfg.read_text())
        agent_cfg["trainer"]["close_environment_at_exit"] = False
        agent_cfg["agent"]["experiment"]["write_interval"] = 0
        agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
        agent_cfg["agent"]["experiment"]["wandb"] = False
        runner = TanhRunner(wrapped_env, agent_cfg)
        print(f"[INFO] Loading model checkpoint from: {checkpoint}")
        runner.agent.load(str(checkpoint))
        runner.agent.enable_training_mode(False, apply_to_models=True)

    observations, _ = wrapped_env.reset()
    step = 0
    success_count = torch.zeros((), dtype=torch.long, device=base.device)
    episode_count = torch.zeros((), dtype=torch.long, device=base.device)
    dropped_count = torch.zeros((), dtype=torch.long, device=base.device)
    excessive_force_count = torch.zeros((), dtype=torch.long, device=base.device)
    lift_count = torch.zeros((), dtype=torch.long, device=base.device)
    final_height_count = torch.zeros((), dtype=torch.long, device=base.device)
    episode_lifted = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    hand_term = base.action_manager.get_term("hand")
    lift_threshold_m = float(env_cfg.terminations.success.params["target_height_m"])
    action_sum = torch.zeros(hand_term.action_dim, dtype=torch.float32, device=base.device)
    force_sum = torch.zeros(5, dtype=torch.float32, device=base.device)
    contact_sum = torch.zeros(5, dtype=torch.float32, device=base.device)
    success_condition_counts = {
        name: torch.zeros((), dtype=torch.long, device=base.device)
        for name in ("lift_threshold", "valid_contact", "inactive_open", "step_ready", "pre_hold_valid", "hold_ready")
    }
    sample_count = 0
    # Report the selected evaluation mass.
    env_mass_kg = getattr(base, "_a2d_target_mass_kg", None)
    mass_tiers = [] if env_mass_kg is None else sorted(set(env_mass_kg.tolist()))
    mass_stats = {
        mass: torch.zeros(4, dtype=torch.long, device=base.device) for mass in mass_tiers
    }
    while base.sim.is_running():
        start = time.time()
        with torch.inference_mode():
            target = base.scene["target"]
            lift = target.data.root_pos_w[:, 2] - base._a2d_object_spawn_pos_w[:, 2]
            episode_lifted |= lift >= lift_threshold_m
            if args_cli.scripted:
                actions = torch.ones((base.num_envs, 6), device=base.device)
            else:
                outputs = runner.agent.act(observations, wrapped_env.state(), timestep=0, timesteps=0)
                actions = outputs[-1].get("mean_actions", outputs[0])
                actions = actions.tanh()
            observations, _, terminated, truncated, _ = wrapped_env.step(actions)
        success = base.termination_manager.get_term("success")
        final_height = base._a2d_outcome_events.last_success
        done = torch.logical_or(terminated, truncated).reshape(-1)
        success_conditions = {
            "lift_threshold": base._a2d_success_lifted,
            "valid_contact": base._a2d_success_valid_contact,
            "inactive_open": base._a2d_success_inactive_valid,
            "step_ready": base._a2d_success_step_ready,
            "hold_ready": base._a2d_success_hold_ready,
        }
        success_conditions["pre_hold_valid"] = (
            success_conditions["lift_threshold"]
            & success_conditions["valid_contact"]
            & success_conditions["inactive_open"]
            & success_conditions["step_ready"]
        )
        for name, condition in success_conditions.items():
            success_condition_counts[name] += condition[done].sum()
        episode_lifted |= success
        success_count += success.sum()
        final_height_count += final_height.sum()
        episode_count += done.sum()
        lift_count += episode_lifted[done].sum()
        for mass, stats in mass_stats.items():
            tier_done = done & (env_mass_kg == mass)
            stats += torch.stack(
                (
                    tier_done.sum(),
                    (success & tier_done).sum(),
                    episode_lifted[tier_done].sum(),
                    (final_height & tier_done).sum(),
                )
            )
        episode_lifted[done] = False
        dropped_count += base.termination_manager.get_term("dropped").sum()
        if "excessive_force" in base.termination_manager.active_terms:
            excessive_force_count += base.termination_manager.get_term("excessive_force").sum()
        force = torch.linalg.norm(
            filtered_force_vectors_w(base, FINGERTIP_SENSOR_NAMES), dim=-1
        )
        action_sum += actions.sum(dim=0)
        force_sum += force.sum(dim=0)
        contact_sum += (force >= 0.5).to(dtype=torch.float32).sum(dim=0)
        sample_count += base.num_envs
        step += 1
        max_steps = args_cli.steps if args_cli.steps is not None else (
            500 if args_cli.scripted else None
        )
        if max_steps is not None and step >= max_steps:
            break
        sleep = step_dt - (time.time() - start)
        if args_cli.real_time and sleep > 0.0:
            time.sleep(sleep)

    print("[A2D-PowerGrasp-Eval] steps", step)
    completed = int(episode_count.item())
    successes = int(success_count.item())
    success_rate = successes / completed if completed else 0.0
    print("[A2D-PowerGrasp-Eval] episodes", completed)
    print("[A2D-PowerGrasp-Eval] successes", successes)
    print("[A2D-PowerGrasp-Eval] success_rate", success_rate)
    print(
        "[A2D-PowerGrasp-Eval] lift_only_rate",
        int(lift_count.item()) / completed if completed else 0.0,
    )
    print(
        "[A2D-PowerGrasp-Eval] final_height_rate",
        int(final_height_count.item()) / completed if completed else 0.0,
    )
    for mass, stats in mass_stats.items():
        tier_episodes, tier_successes, tier_lifts, tier_final_height = (
            int(value) for value in stats.tolist()
        )
        print(
            f"[A2D-PowerGrasp-Eval] mass_{mass:.2f}kg episodes={tier_episodes} "
            f"success_rate={tier_successes / max(1, tier_episodes):.4f} "
            f"lift_only_rate={tier_lifts / max(1, tier_episodes):.4f} "
            f"final_height_rate={tier_final_height / max(1, tier_episodes):.4f}"
        )
    print("[A2D-PowerGrasp-Eval] dropped_count", int(dropped_count.item()))
    print("[A2D-PowerGrasp-Eval] excessive_force_count", int(excessive_force_count.item()))
    print("[A2D-PowerGrasp-Eval] mean_action", (action_sum / sample_count).tolist())
    print("[A2D-PowerGrasp-Eval] mean_force_n", (force_sum / sample_count).tolist())
    print("[A2D-PowerGrasp-Eval] contact_rate", (contact_sum / sample_count).tolist())
    for name, count in success_condition_counts.items():
        print(
            f"[A2D-PowerGrasp-Eval] final_{name}_rate",
            int(count.item()) / completed if completed else 0.0,
        )
    log = base.extras.get("log", {})
    for name in (
        "Metrics/preclose_any_contact_rate",
        "Metrics/static_force_residual_ratio",
    ):
        if name in log:
            value = log[name]
            print(f"[A2D-PowerGrasp-Eval] {name}", float(value.item()))
    if args_cli.require_success and successes != completed:
        raise RuntimeError(
            f"Only {successes}/{completed} evaluation episodes succeeded"
        )
    env.close()


if __name__ == "__main__":
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "skrl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        main(env_cfg, agent_cfg)
