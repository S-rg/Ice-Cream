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
# (https://github.com/datamllab/rlcard) for this library.
# Changes: wrapped as a PolicyNet that scores every action of the game's action
# space in one batched pass (the flattened observation concatenated with each
# action's one-hot encoding, RLCard's fallback when a game has no action
# features) and returns the scores as masked logits, so the network plugs into
# this library's agents, checkpoints and evaluation.
"""DMC value network: Q(observation, action) from an MLP over [obs ; one-hot(action)]."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from tabletop_rl.core.spaces import flat_dim, flatten_batch
from tabletop_rl.nn.base import NEG_INF, ModelSpec, PolicyNet, PolicyOutput
from tabletop_rl.nn.registry import register_model


@register_model("dmc_mlp")
class DMCPolicyNet(PolicyNet):
    """Scores every action as Q(s, a); masked scores are returned as logits."""

    def __init__(self, spec: ModelSpec, mlp_layers: Sequence[int] = (512, 512, 512, 512, 512)) -> None:
        super().__init__()
        self.spec = spec
        self.num_actions = spec.num_actions
        dims = [flat_dim(spec.obs_space) + self.num_actions] + list(mlp_layers)
        fc: list[nn.Module] = []
        for i in range(len(dims) - 1):
            fc += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        fc.append(nn.Linear(dims[-1], 1))
        self.fc_layers = nn.Sequential(*fc)
        self.register_buffer("eye", torch.eye(self.num_actions), persistent=False)

    def initial_state(self, batch_size, device="cpu"):
        return None

    def q_values(self, obs, actions: torch.Tensor) -> torch.Tensor:
        """Q(s, a) for paired rows of observations and action indices: [B]."""
        x = torch.cat([flatten_batch(self.spec.obs_space, obs), self.eye[actions]], dim=1)
        return self.fc_layers(x).flatten()

    def forward(self, obs, state: Optional[torch.Tensor], mask: torch.Tensor, privileged=None) -> PolicyOutput:
        flat = flatten_batch(self.spec.obs_space, obs)
        b, a = flat.shape[0], self.num_actions
        x = torch.cat([flat.unsqueeze(1).expand(b, a, -1), self.eye.unsqueeze(0).expand(b, a, a)], dim=2)
        q = self.fc_layers(x).squeeze(-1)
        return PolicyOutput(logits=q.masked_fill(~mask.bool(), NEG_INF), raw_logits=q, q=q)
