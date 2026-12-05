"""Train the A2D power-grasp policy with skrl PPO.

Adapted from TacSL_IAR/XHand1/scripts/skrl/train.py.
"""

import argparse
import sys

from isaaclab.app import add_launcher_args, launch_simulation


parser = argparse.ArgumentParser(description="Train the A2D power-grasp policy with skrl PPO.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default="Isaac-A2D-Grasp-V30-v0")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--export_io_descriptors", action="store_true", default=False)
parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
parser.add_argument("--wandb_project", type=str, default="dexgrasplab")
parser.add_argument("--wandb_entity", type=str, default=None)
add_launcher_args(parser)
parser.set_defaults(headless=True)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True
if args_cli.task != "Isaac-A2D-Grasp-V30-v0":
    parser.error("Only Isaac-A2D-Grasp-V30-v0 is registered")
default_hydra_args = [
    "env.sim.physics.gpu_collision_stack_size=2147483648",
    "agent.agent.experiment.directory=a2d_grasp_v30",
    "agent.agent.experiment.experiment_name=quadratic_force",
]
# Explicit Hydra arguments still override these training-only defaults.
sys.argv = [sys.argv[0]] + default_hydra_args + hydra_args


import os
import random
import time
from datetime import datetime

import gymnasium as gym
from tanh_policy import make_runner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.hydra import resolve_task_config

import isaaclab_tasks  # noqa: F401
import dexgrasplab  # noqa: F401


def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: dict) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    from dexgrasplab.rl.v30.data import MASS_LEVELS_KG, OBJECT_ORDER

    mass_levels = env_cfg.events.reset_from_grasp_pool.params.get("mass_levels_kg", MASS_LEVELS_KG)
    minimum_envs = len(OBJECT_ORDER) * len(mass_levels)
    if env_cfg.scene.num_envs < minimum_envs or env_cfg.scene.num_envs % minimum_envs:
        raise ValueError(
            f"V30 needs num_envs to be a multiple of {minimum_envs}; "
            f"got {env_cfg.scene.num_envs}."
        )
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.max_iterations:
        agent_cfg["trainer"]["timesteps"] = args_cli.max_iterations * agent_cfg["agent"]["rollouts"]
    agent_cfg["trainer"]["close_environment_at_exit"] = False

    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)
    agent_cfg["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["seed"]
    env_cfg.seed = agent_cfg["seed"]
    print(f"[INFO] Training task={args_cli.task}, envs={env_cfg.scene.num_envs}, headless={args_cli.headless}")
    spawn = env_cfg.scene.target.spawn
    objects = [asset.usd_path for asset in spawn.assets_cfg] if hasattr(spawn, "assets_cfg") else [spawn.usd_path]
    print(f"[INFO] Training object(s): {objects}")
    print(f"[INFO] Training reset pool: {env_cfg.actions.hand.reset_pool_path}")
    print(f"[INFO] Policy observation preprocessor: {agent_cfg['agent']['observation_preprocessor']}")
    print(
        f"[INFO] Actor={agent_cfg['models']['policy']['class']}, "
        f"PPO ratio_clip={agent_cfg['agent']['ratio_clip']}, "
        f"critic_values={agent_cfg['agent']['value_clip']}"
    )

    if args_cli.wandb:
        experiment_cfg = agent_cfg["agent"]["experiment"]
        wandb_kwargs = dict(experiment_cfg.get("wandb_kwargs", {}))
        wandb_kwargs["project"] = args_cli.wandb_project
        if args_cli.wandb_entity:
            wandb_kwargs["entity"] = args_cli.wandb_entity
        wandb_kwargs["settings"] = {
            "x_disable_stats": True,
            "x_disable_machine_info": True,
        }
        experiment_cfg["wandb"] = True
        experiment_cfg["wandb_kwargs"] = wandb_kwargs

    log_root = os.path.abspath(os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"]))
    log_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_ppo_torch"
    if agent_cfg["agent"]["experiment"]["experiment_name"]:
        log_name += f"_{agent_cfg['agent']['experiment']['experiment_name']}"
    agent_cfg["agent"]["experiment"]["directory"] = log_root
    agent_cfg["agent"]["experiment"]["experiment_name"] = log_name
    log_dir = os.path.join(log_root, log_name)
    print(f"[INFO] Logging experiment in directory: {log_dir}")
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    resume_path = retrieve_file_path(args_cli.checkpoint) if args_cli.checkpoint else None
    env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    env_cfg.log_dir = log_dir
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    start_time = time.time()
    wrapped_env = SkrlVecEnvWrapper(env, ml_framework="torch")
    wrapped_env, runner = make_runner(wrapped_env, agent_cfg)
    if args_cli.wandb:
        import wandb

        print(f"[INFO] W&B run: {wandb.run.url}", flush=True)
    if resume_path:
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.agent.load(resume_path)
    runner.run()
    print(f"Training time: {round(time.time() - start_time, 2)} seconds")
    if args_cli.wandb:
        if hasattr(runner.agent, "writer"):
            runner.agent.writer.close()
        wandb.finish()
    env.close()


if __name__ == "__main__":
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "skrl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        main(env_cfg, agent_cfg)
