# Copyright 2021 RLCard Team of Texas A&M University
# Copyright 2021 DouZero Team of Kwai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MODIFIED from RLCard's rlcard/agents/dmc_agent/model.py (DMCNet)
# (https://github.com/datamllab/rlcard) for the Ice Cream training library.
# Changes: wrapped as a PolicyNet that scores every action of the fixed Ice
# Cream action layout in one batched pass (observation concatenated with each
# action's one-hot encoding, RLCard's fallback when a game has no action
# features) and returns the scores as masked logits, so the network plugs into
# this library's agents, checkpoints and evaluation.
"""DMC value network: Q(observation, action) from an MLP over [obs ; one-hot(action)]."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from icecream import ActionLayout
from icecream_rl.models.base import PolicyNet, PolicyOutput
from icecream_rl.models.registry import register_model
from icecream_rl.obs.flat import FLAT_OBS_DIM


@register_model("dmc_mlp")
class DMCPolicyNet(PolicyNet):
    """Scores every action as Q(s, a); masked scores are returned as logits."""

    obs_view = "flat"

    def __init__(
        self,
        in_dim: int = FLAT_OBS_DIM,
        mlp_layers: Sequence[int] = (512, 512, 512, 512, 512),
        num_players: int = 2,
        max_slots: int = 4,
    ) -> None:
        super().__init__()
        self.layout = ActionLayout(num_players, max_slots)
        self.num_actions = self.layout.total_actions
        self.mlp_layers = list(mlp_layers)
        dims = [in_dim + self.num_actions] + self.mlp_layers
        fc: list[nn.Module] = []
        for i in range(len(dims) - 1):
            fc.append(nn.Linear(dims[i], dims[i + 1]))
            fc.append(nn.ReLU())
        fc.append(nn.Linear(dims[-1], 1))
        self.fc_layers = nn.Sequential(*fc)
        self.register_buffer("eye", torch.eye(self.num_actions), persistent=False)

    def initial_state(self, batch_size: int, device: torch.device | str = "cpu") -> None:
        return None

    def q_values(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Q(s, a) for paired rows of observations and action indices: [B]."""
        x = torch.cat([torch.flatten(obs, 1), self.eye[actions]], dim=1)
        return self.fc_layers(x).flatten()

    def forward(
        self,
        obs: torch.Tensor,
        state: Optional[torch.Tensor],
        mask: torch.Tensor,
        privileged: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        b, a = obs.shape[0], self.num_actions
        obs_rep = torch.flatten(obs, 1).unsqueeze(1).expand(b, a, -1)
        act = self.eye.unsqueeze(0).expand(b, a, a)
        q = self.fc_layers(torch.cat([obs_rep, act], dim=2)).squeeze(-1)  # [B, A]
        logits = q.masked_fill(~mask, -1e9)
        return PolicyOutput(logits=logits, value=None, aux={}, state=None)
