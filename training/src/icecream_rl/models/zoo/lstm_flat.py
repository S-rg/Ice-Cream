"""LSTM flat observation policy network."""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn

from icecream import ActionLayout
from icecream_rl.models.base import PolicyNet, PolicyOutput
from icecream_rl.models.heads.factored import build_flat_policy_head
from icecream_rl.models.memory.lstm import LSTMMemory
from icecream_rl.models.registry import register_model
from icecream_rl.obs.flat import FLAT_OBS_DIM
from icecream_rl.obs.privileged import PRIV_DIM


@register_model("lstm_flat")
class LSTMFlatPolicyNet(PolicyNet):
    """LSTM recurrent policy network consuming flat observation."""

    obs_view = "flat"

    def __init__(
        self,
        in_dim: int = FLAT_OBS_DIM,
        hidden_dim: int = 256,
        num_players: int = 2,
        max_slots: int = 4,
        activation: str = "relu",
        dropout: float = 0.0,
        priv_dim: int = PRIV_DIM,
        policy_head: str = "flat",
        pair_rank: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layout = ActionLayout(num_players, max_slots)
        self.priv_dim = priv_dim

        act_cls = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
            "tanh": nn.Tanh,
        }.get(activation.lower(), nn.ReLU)

        in_layers: list[nn.Module] = [
            nn.Linear(in_dim, hidden_dim),
            act_cls(),
        ]
        if dropout > 0.0:
            in_layers.append(nn.Dropout(dropout))
        self.in_proj = nn.Sequential(*in_layers)

        self.memory = LSTMMemory(hidden_dim, hidden_dim)

        self.policy_head = build_flat_policy_head(
            policy_head, hidden_dim, self.layout, pair_rank=pair_rank
        )
        self.value_head = nn.Linear(hidden_dim + priv_dim, 1)

    def initial_state(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        return self.memory.initial_state(batch_size, device=device)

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

        proj = self.in_proj(obs)
        h, next_packed = self.memory(proj, state)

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

        return PolicyOutput(logits=logits, value=value, aux={}, state=next_packed)
