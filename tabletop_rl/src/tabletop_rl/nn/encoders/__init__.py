"""Observation encoders: obs batch -> a context vector (and per-entity embeddings).

=================== ==================== =====================================================
type                 observation space    notes
=================== ==================== =====================================================
``auto``             any                  picks one of the below from the space
``mlp``              Box / Discrete       flattens, then an MLP
``cnn``              Box (C, H, W)        conv stack, optional residual tower (AlphaZero style)
``deepsets``         Entities             per-entity MLP, masked pooling
``set_transformer``  Entities             transformer over entities with a padding mask
``gnn``              Entities             fully-connected relational message passing
``dict``             Dict                 one encoder per key, concatenated
``identity``         Box (D,)             no parameters; the flat observation itself
=================== ==================== =====================================================
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from tabletop_rl.core.spaces import Box, Dict, Discrete, Entities, Space, flat_dim, flatten_batch
from tabletop_rl.nn.layers import activation, mlp
from tabletop_rl.nn.registry import ENCODERS, lookup, register_encoder


class Encoder(nn.Module):
    """Base class. ``out_dim``: width of the context vector. ``entity_dim``: width of
    per-entity embeddings (0 when the encoder has none)."""

    out_dim: int = 0
    entity_dim: int = 0

    def forward(self, obs: Any) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Returns ``(context [B, out_dim], entities [B, N, entity_dim] | None, entity_mask [B, N] | None)``."""
        raise NotImplementedError


def build_encoder(space: Space, cfg: Mapping[str, Any] | None) -> Encoder:
    cfg = dict(cfg or {})
    t = cfg.pop("type", "auto").lower()
    if t == "auto":
        t = auto_type(space)
    return lookup(ENCODERS, "encoder", t)(space, **cfg)


def auto_type(space: Space) -> str:
    if isinstance(space, Box) and len(space.shape) == 3:
        return "cnn"
    if isinstance(space, (Box, Discrete)):
        return "mlp"
    if isinstance(space, Entities):
        return "deepsets"
    if isinstance(space, Dict):
        return "dict"
    raise TypeError(f"No default encoder for {space!r}")


@register_encoder("identity")
class IdentityEncoder(Encoder):
    def __init__(self, space: Space) -> None:
        super().__init__()
        self.space = space
        self.out_dim = flat_dim(space)

    def forward(self, obs):
        return flatten_batch(self.space, obs), None, None


@register_encoder("mlp")
class MLPEncoder(Encoder):
    def __init__(self, space: Space, hidden: Sequence[int] | int = (256, 256), activation: str = "relu",
                 dropout: float = 0.0, layer_norm: bool = False) -> None:
        super().__init__()
        self.space = space
        hidden = [hidden] if isinstance(hidden, int) else list(hidden)
        self.net = mlp(flat_dim(space), hidden, None, activation, dropout, layer_norm)
        self.out_dim = hidden[-1]

    def forward(self, obs):
        return self.net(flatten_batch(self.space, obs)), None, None


class _ResBlock(nn.Module):
    def __init__(self, ch: int, act: str) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)
        self.act = activation(act)

    def forward(self, x):
        y = self.act(self.b1(self.c1(x)))
        return self.act(x + self.b2(self.c2(y)))


@register_encoder("cnn")
class CNNEncoder(Encoder):
    """Conv stem, ``res_blocks`` residual blocks, then a linear layer to ``out_dim``.

    ``res_blocks > 0`` gives the AlphaZero tower; ``channels`` is a list for a plain conv stack.
    """

    def __init__(self, space: Box, channels: Sequence[int] | int = 64, res_blocks: int = 0,
                 out_dim: int = 256, activation: str = "relu") -> None:
        super().__init__()
        if not (isinstance(space, Box) and len(space.shape) == 3):
            raise TypeError("cnn needs a Box observation of shape (C, H, W)")
        c, h, w = space.shape
        chans = [channels] if isinstance(channels, int) else list(channels)
        layers: list[nn.Module] = []
        d = c
        for ch in chans:
            layers += [nn.Conv2d(d, ch, 3, padding=1), nn.BatchNorm2d(ch) if res_blocks else nn.Identity(),
                       _act(activation)]
            d = ch
        layers += [_ResBlock(d, activation) for _ in range(res_blocks)]
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Linear(d * h * w, out_dim), _act(activation))
        self.out_dim = out_dim

    def forward(self, obs):
        x = self.conv(obs.float())
        return self.fc(x.flatten(1)), None, None


def _act(name: str) -> nn.Module:
    return activation(name)


def _pool(h: torch.Tensor, mask: torch.Tensor, how: str) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    if how == "sum":
        return (h * m).sum(1)
    if how == "max":
        return h.masked_fill(~mask.unsqueeze(-1), -1e9).max(1).values * (mask.any(1, keepdim=True).float())
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


@register_encoder("deepsets")
class DeepSetsEncoder(Encoder):
    def __init__(self, space: Entities, d_model: int = 128, pooling: str = "mean",
                 out_dim: Optional[int] = None, activation: str = "relu") -> None:
        super().__init__()
        self.phi = mlp(space.feat_dim, [d_model, d_model], None, activation)
        self.pooling = pooling
        self.out_dim = out_dim or d_model
        self.rho = mlp(d_model, [self.out_dim], None, activation)
        self.entity_dim = d_model

    def forward(self, obs):
        mask = obs["mask"].bool()
        h = self.phi(obs["features"].float())
        return self.rho(_pool(h, mask, self.pooling)), h, mask


@register_encoder("set_transformer")
class SetTransformerEncoder(Encoder):
    def __init__(self, space: Entities, d_model: int = 128, n_heads: int = 4, n_layers: int = 2,
                 dropout: float = 0.0, pooling: str = "mean") -> None:
        super().__init__()
        self.embed = nn.Linear(space.feat_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout, batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.pooling = pooling
        self.out_dim = self.entity_dim = d_model

    def forward(self, obs):
        mask = obs["mask"].bool()
        # Rows with no entities would make attention NaN; give them one dummy key.
        safe = mask.clone()
        safe[~mask.any(1), 0] = True
        h = self.tf(self.embed(obs["features"].float()), src_key_padding_mask=~safe)
        return _pool(h, mask, self.pooling), h, mask


@register_encoder("gnn")
class RelationalGNNEncoder(Encoder):
    """Message passing over the complete graph of valid entities."""

    def __init__(self, space: Entities, d_model: int = 128, n_layers: int = 2, activation: str = "relu",
                 pooling: str = "mean") -> None:
        super().__init__()
        self.embed = nn.Linear(space.feat_dim, d_model)
        self.msg = nn.ModuleList([mlp(2 * d_model, [d_model], d_model, activation) for _ in range(n_layers)])
        self.upd = nn.ModuleList([mlp(2 * d_model, [d_model], d_model, activation) for _ in range(n_layers)])
        self.pooling = pooling
        self.out_dim = self.entity_dim = d_model

    def forward(self, obs):
        mask = obs["mask"].bool()
        h = self.embed(obs["features"].float())
        n = h.shape[1]
        adj = (mask.unsqueeze(1) & mask.unsqueeze(2)).float()  # [B, N, N]
        adj = adj * (1 - torch.eye(n, device=h.device))
        deg = adj.sum(-1, keepdim=True).clamp(min=1.0)
        for msg, upd in zip(self.msg, self.upd):
            pair = torch.cat([h.unsqueeze(2).expand(-1, -1, n, -1), h.unsqueeze(1).expand(-1, n, -1, -1)], -1)
            m = (msg(pair) * adj.unsqueeze(-1)).sum(2) / deg
            h = h + upd(torch.cat([h, m], -1))
        return _pool(h, mask, self.pooling), h, mask


@register_encoder("dict")
class DictEncoder(Encoder):
    """One encoder per key (``encoders: {key: {type: ...}}``, auto otherwise); contexts are
    concatenated and projected to ``out_dim``. Entity embeddings come from the first
    entity-producing sub-encoder (or ``entities_from``)."""

    def __init__(self, space: Dict, encoders: Optional[Mapping[str, Any]] = None, out_dim: int = 256,
                 entities_from: Optional[str] = None, activation: str = "relu") -> None:
        super().__init__()
        encoders = dict(encoders or {})
        self.subs = nn.ModuleDict({k: build_encoder(s, encoders.get(k)) for k, s in space.spaces.items()})
        self.entities_from = entities_from or next(
            (k for k, e in self.subs.items() if e.entity_dim), None)
        total = sum(e.out_dim for e in self.subs.values())
        self.proj = nn.Sequential(nn.Linear(total, out_dim), _act(activation))
        self.out_dim = out_dim
        self.entity_dim = self.subs[self.entities_from].entity_dim if self.entities_from else 0

    def forward(self, obs):
        ctx, ent, emask = [], None, None
        for k, enc in self.subs.items():
            g, e, m = enc(obs[k])
            ctx.append(g)
            if k == self.entities_from:
                ent, emask = e, m
        return self.proj(torch.cat(ctx, -1)), ent, emask


__all__ = ["Encoder", "build_encoder", "auto_type", "MLPEncoder", "CNNEncoder", "DeepSetsEncoder",
           "SetTransformerEncoder", "RelationalGNNEncoder", "DictEncoder", "IdentityEncoder"]
