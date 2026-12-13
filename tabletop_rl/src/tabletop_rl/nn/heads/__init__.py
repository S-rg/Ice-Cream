"""Actor heads (context -> action logits) and critic heads (context -> values).

Actor heads:

- ``categorical``: an MLP from the context to one logit per action.
- ``pointer``: scores entities. Needs an :class:`~tabletop_rl.core.spaces.Entities`
  observation with ``action_map`` (entity x kind -> action index). Actions that
  no entity maps to are scored from the context, as in ``categorical``.
- ``factored``: several sub-heads (``sub_heads: {name: size}``) combined into the flat
  action space by your function (``assemble: "pkg.module:fn"``, called as
  ``fn(dict_of_logits, num_actions) -> [B, num_actions]``).

Critic heads (``privileged: true`` adds the game's ``state_observation`` to the input):

- ``value``: one value, the observer's.
- ``value_vector``: one value per player, relative order (0 = observer). AlphaZero and n-player search use it.
- ``q``: one value per action, Q(s, a) for the observer.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from tabletop_rl.nn.base import ModelSpec
from tabletop_rl.nn.layers import mlp
from tabletop_rl.nn.registry import ACTOR_HEADS, CRITIC_HEADS, lookup, register_actor_head, register_critic_head


class ActorHead(nn.Module):
    needs_entities: bool = False

    def forward(self, ctx: torch.Tensor, entities: Optional[torch.Tensor], entity_mask: Optional[torch.Tensor],
                action_map: Optional[torch.Tensor]) -> torch.Tensor:
        """Unmasked logits ``[B, num_actions]``."""
        raise NotImplementedError


class CriticHead(nn.Module):
    kind: str = "value"  # "value" | "value_vector" | "q"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def build_actor_head(ctx_dim: int, entity_dim: int, spec: ModelSpec, cfg: Mapping[str, Any] | None) -> ActorHead:
    cfg = dict(cfg or {})
    t = cfg.pop("type", "categorical").lower()
    return lookup(ACTOR_HEADS, "actor head", t)(ctx_dim, entity_dim, spec, **cfg)


def build_critic_head(in_dim: int, spec: ModelSpec, cfg: Mapping[str, Any]) -> CriticHead:
    cfg = dict(cfg)
    t = cfg.pop("type", "value").lower()
    cfg.pop("privileged", None)
    return lookup(CRITIC_HEADS, "critic head", t)(in_dim, spec, **cfg)


@register_actor_head("categorical")
class CategoricalHead(ActorHead):
    def __init__(self, ctx_dim: int, entity_dim: int, spec: ModelSpec, hidden: Sequence[int] = (),
                 activation: str = "relu") -> None:
        super().__init__()
        self.net = mlp(ctx_dim, list(hidden), spec.num_actions, activation)

    def forward(self, ctx, entities, entity_mask, action_map):
        return self.net(ctx)


@register_actor_head("pointer")
class PointerHead(ActorHead):
    needs_entities = True

    def __init__(self, ctx_dim: int, entity_dim: int, spec: ModelSpec, hidden: int = 128,
                 activation: str = "relu", key: Optional[str] = None) -> None:
        super().__init__()
        self.key = key  # which Entities field of a Dict observation holds the action map
        if not entity_dim:
            raise ValueError("pointer head needs an encoder that produces entity embeddings (deepsets, set_transformer, gnn)")
        kinds = _pointer_kinds(spec.obs_space)
        if not kinds:
            raise ValueError("pointer head needs an Entities observation with num_pointer_actions > 0")
        self.base = nn.Linear(ctx_dim, spec.num_actions)
        self.score = mlp(entity_dim + ctx_dim, [hidden], kinds, activation)

    def forward(self, ctx, entities, entity_mask, action_map):
        logits = self.base(ctx)
        n = entities.shape[1]
        s = self.score(torch.cat([entities, ctx.unsqueeze(1).expand(-1, n, -1)], -1))  # [B, N, K]
        valid = (action_map >= 0) & entity_mask.unsqueeze(-1)
        idx = action_map.clamp(min=0).long().flatten(1)
        return logits.scatter_add(1, idx, (s * valid).flatten(1))


def _pointer_kinds(space) -> int:
    from tabletop_rl.core.spaces import Dict, Entities

    if isinstance(space, Entities):
        return space.num_pointer_actions
    if isinstance(space, Dict):
        return max((_pointer_kinds(s) for s in space.spaces.values()), default=0)
    return 0


@register_actor_head("factored")
class FactoredHead(ActorHead):
    def __init__(self, ctx_dim: int, entity_dim: int, spec: ModelSpec, sub_heads: Mapping[str, int] = None,
                 assemble: str = "", hidden: Sequence[int] = (), activation: str = "relu") -> None:
        super().__init__()
        if not sub_heads or not assemble:
            raise ValueError("factored head needs sub_heads: {name: size} and assemble: 'pkg.module:fn'")
        self.heads = nn.ModuleDict({k: mlp(ctx_dim, list(hidden), int(n), activation) for k, n in sub_heads.items()})
        mod, fn = assemble.split(":")
        self.assemble = getattr(importlib.import_module(mod), fn)
        self.num_actions = spec.num_actions

    def forward(self, ctx, entities, entity_mask, action_map):
        return self.assemble({k: h(ctx) for k, h in self.heads.items()}, self.num_actions)


@register_critic_head("value")
class ValueHead(CriticHead):
    kind = "value"

    def __init__(self, in_dim: int, spec: ModelSpec, hidden: Sequence[int] = (256,), activation: str = "relu",
                 squash: str = "none") -> None:
        super().__init__()
        self.net = mlp(in_dim, list(hidden), 1, activation)
        self.squash = squash

    def forward(self, x):
        v = self.net(x).squeeze(-1)
        return torch.tanh(v) if self.squash == "tanh" else v


@register_critic_head("value_vector")
class ValueVectorHead(CriticHead):
    kind = "value_vector"

    def __init__(self, in_dim: int, spec: ModelSpec, hidden: Sequence[int] = (256,), activation: str = "relu",
                 squash: str = "none") -> None:
        super().__init__()
        self.net = mlp(in_dim, list(hidden), spec.num_players, activation)
        self.squash = squash

    def forward(self, x):
        v = self.net(x)
        return torch.tanh(v) if self.squash == "tanh" else v


@register_critic_head("q")
class QHead(CriticHead):
    kind = "q"

    def __init__(self, in_dim: int, spec: ModelSpec, hidden: Sequence[int] = (256,), activation: str = "relu") -> None:
        super().__init__()
        self.net = mlp(in_dim, list(hidden), spec.num_actions, activation)

    def forward(self, x):
        return self.net(x)


__all__ = ["ActorHead", "CriticHead", "build_actor_head", "build_critic_head", "CategoricalHead", "PointerHead",
           "FactoredHead", "ValueHead", "ValueVectorHead", "QHead"]
