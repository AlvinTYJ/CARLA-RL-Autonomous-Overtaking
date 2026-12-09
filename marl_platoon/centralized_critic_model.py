#!/usr/bin/env python
"""
Centralized critic model for platoon training.

Actor uses only local observation (`obs`), critic uses (`obs` + `state`).
Compatible with RLlib old API stack (Ray 2.7.x, Python 3.7).

Handles both:
- Dict obs space: {"obs": Box(19,), "state": Box(58,)}
- Flat Box obs space: Box(77,) (when RLlib preprocessor flattens the Dict)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ray.rllib.models.torch.torch_modelv2 import TorchModelV2

LOCAL_DIM = 19
STATE_DIM = 58


class PlatoonCentralizedCriticModel(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        # Detect whether obs_space is Dict or flattened Box.
        self._is_dict = hasattr(obs_space, "spaces") or hasattr(obs_space, "original_space")

        if self._is_dict:
            orig = getattr(obs_space, "original_space", obs_space)
            local_dim = int(np.product(orig["obs"].shape))
            state_dim = int(np.product(orig["state"].shape))
        else:
            flat_dim = int(np.product(obs_space.shape))
            local_dim = LOCAL_DIM
            state_dim = flat_dim - LOCAL_DIM

        self._local_dim = local_dim
        self._state_dim = state_dim

        hidden = 256
        self.actor = nn.Sequential(
            nn.Linear(local_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, num_outputs),
        )
        self.critic = nn.Sequential(
            nn.Linear(local_dim + state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

        self._last_vf_in = None

    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]

        if isinstance(obs, dict):
            local_obs = obs["obs"].float()
            global_state = obs["state"].float()
        else:
            flat = obs.float()
            if flat.dim() > 2:
                flat = torch.flatten(flat, start_dim=1)
            local_obs = flat[:, :self._local_dim]
            global_state = flat[:, self._local_dim:]

        if local_obs.dim() > 2:
            local_obs = torch.flatten(local_obs, start_dim=1)
        if global_state.dim() > 2:
            global_state = torch.flatten(global_state, start_dim=1)

        self._last_vf_in = torch.cat([local_obs, global_state], dim=1)
        logits = self.actor(local_obs)
        return logits, state

    def value_function(self):
        assert self._last_vf_in is not None, "value_function() before forward()"
        return self.critic(self._last_vf_in).squeeze(1)
