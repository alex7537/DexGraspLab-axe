"""Gym registration for the retained A2D grasp policy."""

import gymnasium as gym


gym.register(
    id="Isaac-A2D-Grasp-V30-v0",
    entry_point=f"{__name__}.v30.env:A2DGraspV30Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v30.env_cfg:A2DGraspV30EnvCfg",
        "skrl_cfg_entry_point": f"{__name__}.v30:skrl_ppo_cfg.yaml",
    },
)
