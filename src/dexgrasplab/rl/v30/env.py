"""Per-mass Power-grasp outcomes and fingertip-force diagnostics."""

import torch
from isaaclab.envs import ManagerBasedRLEnv

from .data import MASS_LEVELS_KG


class A2DGraspV30Env(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        self._mass_levels_kg = tuple(
            cfg.events.reset_from_grasp_pool.params.get("mass_levels_kg", MASS_LEVELS_KG)
        )
        super().__init__(cfg, **kwargs)
        self._mass_ever_lifted = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._mass_ever_overforce = torch.zeros_like(self._mass_ever_lifted)
        self._mass_outcomes = torch.zeros((len(self._mass_levels_kg), 256, 3), device=self.device)
        self._mass_counts = [0] * len(self._mass_levels_kg)
        self._mass_cursor = [0] * len(self._mass_levels_kg)

    def step(self, action):
        previous_type = self._a2d_grasp_type.clone()
        result = super().step(action)
        done = result[2] | result[3]
        # These termination flags describe the pre-reset terminal state.
        state = self._a2d_grasp_reward
        events = self._a2d_outcome_events
        lifted = state.height >= 0.04
        self._mass_ever_lifted |= lifted
        over = events.last_overforce
        self._mass_ever_overforce |= over
        final = events.last_success
        force = state.force
        log = result[4].setdefault("log", {})
        for i, name in enumerate(self.reward_manager.active_terms):
            weighted = self.reward_manager._step_reward[:, i]
            weight = self.reward_manager.get_term_cfg(name).weight
            log[f"RewardTerms/{name}_raw"] = (weighted / weight).mean()
            log[f"RewardTerms/{name}_weighted"] = weighted.mean()
        log["RewardTerms/total_weighted"] = self.reward_manager._step_reward.sum(-1).mean()
        log["RewardTerms/pose_object_raw"] = state.object_cost.mean()
        log["RewardTerms/pose_hand_opening_raw"] = state.hand_cost.mean()
        log["Force/total_mean_N"] = force.sum(-1).mean()
        log["Force/peak_N"] = force.max()
        carrying = (self.episode_length_buf >= self.action_manager.get_term("hand").cfg.lift_start_step) & ~done
        for i, mass in enumerate(self._mass_levels_kg):
            group = torch.isclose(self._a2d_target_mass_kg, torch.tensor(mass, device=self.device))
            completed = group & done & (previous_type == 2)
            values = torch.stack((self._mass_ever_lifted[completed], final[completed], self._mass_ever_overforce[completed]), -1).float()[-256:]
            n = len(values)
            if n:
                indices = (torch.arange(n, device=self.device) + self._mass_cursor[i]) % 256
                self._mass_outcomes[i, indices] = values
                self._mass_cursor[i] = (self._mass_cursor[i] + n) % 256
                self._mass_counts[i] = min(256, self._mass_counts[i] + n)
            prefix = f"Mass/{round(mass * 1000)}g/Power"
            if self._mass_counts[i]:
                mean = self._mass_outcomes[i, :self._mass_counts[i]].mean(0)
                for j, name in enumerate(("once_4cm", "end_4cm", "overforce")):
                    log[f"{prefix}/{name}"] = mean[j]
                log[f"{prefix}/rolling_episodes"] = mean.new_tensor(self._mass_counts[i])
            selected = group & carrying & (self._a2d_grasp_type == 2)
            if selected.any():
                samples = force[selected]
                contacts = samples > 0.1
                for j, name in enumerate(("thumb", "index", "middle", "ring", "little")):
                    log[f"{prefix}/force_mean_N/{name}"] = samples[:, j].mean()
                    log[f"{prefix}/contact_fraction/{name}"] = contacts[:, j].float().mean()
        self._mass_ever_lifted[done] = False
        self._mass_ever_overforce[done] = False
        return result
