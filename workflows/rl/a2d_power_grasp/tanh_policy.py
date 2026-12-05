"""Tanh-Gaussian PPO with one action transform at the simulator boundary."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from skrl.envs.wrappers.torch.base import Wrapper
from skrl.models.torch import GaussianMixin, Model
from skrl.utils.model_instantiators.torch import deterministic_model
from skrl.utils.runner.torch import Runner


def log_jacobian(z):
    """Stable log(1 - tanh(z)**2), including saturated float32 inputs."""
    return 2 * (math.log(2) - z - F.softplus(-2 * z))


class TanhPolicy(GaussianMixin, Model):
    """Store latent z for PPO replay; execute tanh(z) via TanhExecution.

    Keeping z avoids inverting actions rounded to +/-1. The Jacobian cancels
    in PPO ratios for a fixed z; entropy still includes the transformation.
    """

    def __init__(self, observation_space, action_space, device, cfg):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=cfg['clip_log_std'],
                               min_log_std=cfg['min_log_std'], max_log_std=cfg['max_log_std'])
        network = cfg['network']
        if (self.num_observations != 69 or self.num_actions != 6 or len(network) != 1
                or network[0]['input'] != 'OBSERVATIONS' or network[0]['activations'] != 'elu'
                or cfg['output'] != 'ACTIONS'):
            raise ValueError('TanhPolicy requires a supported A2D observation/action size and ELU network configuration')
        initial_log_std = torch.full((self.num_actions,), float(cfg['initial_log_std']))
        self.log_std_parameter = nn.Parameter(initial_log_std)
        widths = [self.num_observations, *network[0]['layers'], self.num_actions]
        layers = []
        for index, (left, right) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(left, right))
            if index < len(widths) - 2:
                layers.append(nn.ELU())
        # Distinct keys prevent old hand-written Gaussian inference loaders
        # from silently executing this policy without its tanh transform.
        self.latent_net = nn.Sequential(*layers)
        self.to(self.device)

    def compute(self, inputs, role=''):
        return self.latent_net(inputs['observations']), {'log_std': self.log_std_parameter}

    def act(self, inputs, role=''):
        mean, outputs = self.compute(inputs, role)
        log_std = outputs['log_std']
        if self._g_clip_log_std:
            log_std = log_std.clamp(self._g_min_log_std, self._g_max_log_std)
        self._g_log_std = log_std
        self._g_num_samples = mean.shape[0]
        self._g_distribution = torch.distributions.Normal(mean, log_std.exp())
        z = self._g_distribution.rsample()
        taken = inputs.get('taken_actions', z)
        log_prob = (self._g_distribution.log_prob(taken) - log_jacobian(taken)).sum(-1, keepdim=True)
        # skrl deterministic evaluation also passes mean_actions through wrapper.
        return z, {'log_prob': log_prob, 'mean_actions': mean, 'log_std': log_std}

    def get_entropy(self, role=''):
        z = self._g_distribution.rsample()
        return self._g_distribution.entropy() + log_jacobian(z)


class TanhExecution(Wrapper):
    @property
    def observation_space(self):
        return self._env.observation_space

    @property
    def action_space(self):
        return self._env.action_space

    def reset(self):
        return self._env.reset()

    def state(self):
        return self._env.state()

    def step(self, latent_actions):
        # Native ActionManager, last_action observation and action_rate reward
        # all receive the same bounded command; controller safety limits remain.
        return self._env.step(latent_actions.tanh())

    def render(self, *args, **kwargs):
        return self._env.render(*args, **kwargs)

    def close(self):
        return self._env.close()


class TanhRunner(Runner):
    def _generate_models(self, env, cfg):
        if (cfg['agent']['class'] != 'PPO' or not cfg['models']['separate']
                or cfg['agent'].get('observation_preprocessor') is not None):
            raise ValueError('TanhRunner requires separate PPO, raw observations and policy-only sampling')
        policy = TanhPolicy(env.observation_space, env.action_space, env.device, cfg['models']['policy'])
        value_cfg = dict(cfg['models']['value'])
        if value_cfg.pop('class') != 'DeterministicMixin':
            raise ValueError('Unsupported critic model')
        value = deterministic_model(observation_space=env.observation_space,
                                    state_space=env.state_space, action_space=env.action_space,
                                    device=env.device, **value_cfg)
        value.init_state_dict(role='value')
        return {'agent': {'policy': policy, 'value': value}}


def make_runner(env, cfg):
    """Apply the retained policy's tanh execution transform exactly once."""
    env = TanhExecution(env)
    return env, TanhRunner(env, cfg)
