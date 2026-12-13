"""Flat MLP and GRU policy models for comparison baselines."""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn

from icecream import ActionLayout
from icecream_rl.models.base import PolicyNet, PolicyOutput
from icecream_rl.models.heads.factored import build_flat_policy_head
from icecream_rl.models.registry import register_model
from icecream_rl.obs.flat import FLAT_OBS_DIM
from icecream_rl.obs.privileged import PRIV_DIM


@register_model("flat_mlp")
class FlatMLPPolicyNet(PolicyNet):
    """Feed-forward baseline policy network consuming flat observation."""

    obs_view = "flat"

    def __init__(
        self,
        in_dim: int = FLAT_OBS_DIM,
        hidden_dim: int = 256,
        num_players: int = 2,
        max_slots: int = 4,
        priv_dim: int = PRIV_DIM,
        policy_head: str = "flat",
        pair_rank: int = 4,
    ) -> None:
        super().__init__()
        self.layout = ActionLayout(num_players, max_slots)
        total_actions = self.layout.total_actions
        self.priv_dim = priv_dim

        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = build_flat_policy_head(
            policy_head, hidden_dim, self.layout, pair_rank=pair_rank
        )
        self.value_head = nn.Linear(hidden_dim + priv_dim, 1)

    def initial_state(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> None:
        return None

    def forward(
        self,
        obs: torch.Tensor,
        state: Optional[torch.Tensor],
        mask: torch.Tensor,
        privileged: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        if isinstance(obs, np_ndarray := type(__import__("numpy").zeros(1))):
            obs = torch.from_numpy(obs).float()
        device = obs.device
        feat = self.trunk(obs)

        logits = self.policy_head(feat)
        logits = logits.masked_fill(~mask, -1e9)

        if privileged is None:
            privileged = torch.zeros(
                (obs.shape[0], self.priv_dim), dtype=torch.float32, device=device
            )
        elif not isinstance(privileged, torch.Tensor):
            privileged = torch.from_numpy(privileged).float().to(device)

        val_in = torch.cat([feat, privileged], dim=-1)
        value = self.value_head(val_in).squeeze(-1)

        return PolicyOutput(logits=logits, value=value, aux={}, state=None)


@register_model("gru_flat")
class GRUFlatPolicyNet(PolicyNet):
    """Recurrent baseline policy network using GRU memory over flat observation."""

    obs_view = "flat"

    def __init__(
        self,
        in_dim: int = FLAT_OBS_DIM,
        hidden_dim: int = 256,
        num_players: int = 2,
        max_slots: int = 4,
        priv_dim: int = PRIV_DIM,
        policy_head: str = "flat",
        pair_rank: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layout = ActionLayout(num_players, max_slots)
        total_actions = self.layout.total_actions
        self.priv_dim = priv_dim

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.policy_head = build_flat_policy_head(
            policy_head, hidden_dim, self.layout, pair_rank=pair_rank
        )
        self.value_head = nn.Linear(hidden_dim + priv_dim, 1)

    def initial_state(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        return torch.zeros(
            (batch_size, self.hidden_dim), dtype=torch.float32, device=device
        )

    def forward(
        self,
        obs: torch.Tensor,
        state: Optional[torch.Tensor],
        mask: torch.Tensor,
        privileged: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs).float()
        device = obs.device
        if state is None:
            state = self.initial_state(obs.shape[0], device=device)

        proj = self.in_proj(obs)
        h = self.gru(proj, state)

        logits = self.policy_head(h)
        logits = logits.masked_fill(~mask, -1e9)

        if privileged is None:
            privileged = torch.zeros(
                (obs.shape[0], self.priv_dim), dtype=torch.float32, device=device
            )
        elif not isinstance(privileged, torch.Tensor):
            privileged = torch.from_numpy(privileged).float().to(device)

        val_in = torch.cat([h, privileged], dim=-1)
        value = self.value_head(val_in).squeeze(-1)

        return PolicyOutput(logits=logits, value=value, aux={}, state=h)
