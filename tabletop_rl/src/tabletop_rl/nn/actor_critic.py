"""``ActorCritic``: a network assembled from swappable parts.

.. code-block:: yaml

    model:
      encoder: {type: cnn, res_blocks: 4, channels: 64}   # torso shared by actor and critic
      memory:  {type: none}                               # or gru / lstm
      actor:   {head: {type: categorical}}
      critic:
        encoder: shared              # "shared" (default), or its own encoder config
        memory: {type: none}         # only for a separate critic encoder
        heads:
          - {type: value_vector, privileged: false, squash: tanh}
      aux:                           # optional auxiliary predictions
        belief: {source: entities, out: 13, loss: ce, weight: 0.5}

``actor`` may also set its own ``encoder`` / ``memory`` (overriding the top-level
ones). ``critic: null`` builds a policy-only network. Every part is looked up in a
registry, so custom parts plug in by name (see :mod:`tabletop_rl.nn.registry`).

Auxiliary targets come from the game's optional ``aux_targets(player)`` method
(a dict of arrays) and are trained by algorithms that support them (PPO, A2C, MAPPO).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tabletop_rl.core.spaces import Dict as DictSpace
from tabletop_rl.nn.base import NEG_INF, ModelSpec, PolicyNet, PolicyOutput
from tabletop_rl.nn.encoders import build_encoder
from tabletop_rl.nn.heads import build_actor_head, build_critic_head
from tabletop_rl.nn.memory import build_memory
from tabletop_rl.nn.registry import register_model


class _Torso(nn.Module):
    def __init__(self, spec: ModelSpec, enc_cfg: Any, mem_cfg: Any) -> None:
        super().__init__()
        self.encoder = build_encoder(spec.obs_space, enc_cfg)
        self.memory = build_memory(self.encoder.out_dim, mem_cfg)
        self.out_dim = self.memory.out_dim
        self.entity_dim = self.encoder.entity_dim
        self.state_dim = self.memory.state_dim

    def forward(self, obs, state):
        g, ent, emask = self.encoder(obs)
        ctx, new_state = self.memory(g, state)
        return ctx, ent, emask, new_state


def _action_map(obs: Any, space: Any, key: Optional[str]) -> Optional[torch.Tensor]:
    if isinstance(obs, Mapping):
        if "action_map" in obs:
            return obs["action_map"]
        if isinstance(space, DictSpace):
            keys = [key] if key else list(space.spaces)
            for k in keys:
                am = _action_map(obs[k], space.spaces[k], None)
                if am is not None:
                    return am
    return None


@register_model("actor_critic")
class ActorCritic(PolicyNet):
    def __init__(
        self,
        spec: ModelSpec,
        encoder: Optional[Mapping[str, Any]] = None,
        memory: Optional[Mapping[str, Any]] = None,
        actor: Optional[Mapping[str, Any]] = None,
        critic: Optional[Mapping[str, Any]] | str = "default",
        aux: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        actor = dict(actor or {})
        enc_cfg = actor.get("encoder", encoder)
        head_key = dict(actor.get("head") or {}).get("key")
        if head_key and isinstance(enc_cfg, Mapping) and str(enc_cfg.get("type", "")).lower() == "dict":
            # The pointer head scores the entities of the field it reads its action map from.
            if enc_cfg.get("entities_from") not in (None, head_key):
                raise ValueError(f"actor head key {head_key!r} differs from encoder entities_from "
                                 f"{enc_cfg['entities_from']!r}")
            enc_cfg = {**enc_cfg, "entities_from": head_key}
        self.actor_torso = _Torso(spec, enc_cfg, actor.get("memory", memory))
        self.actor_head = build_actor_head(self.actor_torso.out_dim, self.actor_torso.entity_dim, spec,
                                           actor.get("head"))
        self._entity_key = (getattr(self.actor_head, "key", None)
                            or getattr(self.actor_torso.encoder, "entities_from", None))

        if critic == "default":
            critic = {"encoder": "shared", "heads": [{"type": "value"}]}
        self.critic_torso: Optional[_Torso] = None
        self.critic_shared = True
        self.critic_heads = nn.ModuleList()
        self.critic_privileged: list[bool] = []
        if critic:
            critic = dict(critic)
            enc = critic.get("encoder", "shared")
            if enc != "shared":
                self.critic_shared = False
                self.critic_torso = _Torso(spec, enc, critic.get("memory"))
            in_dim = self.actor_torso.out_dim if self.critic_shared else self.critic_torso.out_dim
            heads = critic.get("heads") or [critic.get("head", {"type": "value"})]
            for h in heads:
                priv = bool(h.get("privileged", False))
                if priv and not spec.privileged_dim:
                    raise ValueError("privileged critic needs a game with state_observation and a privileged_space")
                self.critic_heads.append(build_critic_head(in_dim + (spec.privileged_dim if priv else 0), spec, h))
                self.critic_privileged.append(priv)

        self.aux_cfg = {k: dict(v) for k, v in (aux or {}).items()}
        self.aux_heads = nn.ModuleDict()
        for name, cfg in self.aux_cfg.items():
            src = cfg.get("source", "context")
            d = self.actor_torso.entity_dim if src == "entities" else self.actor_torso.out_dim
            if not d:
                raise ValueError(f"aux head {name!r} reads entities, but the encoder produces none")
            self.aux_heads[name] = nn.Linear(d, int(cfg["out"]))

        self._a_state = self.actor_torso.state_dim
        self._c_state = self.critic_torso.state_dim if self.critic_torso is not None else 0

    # ------------------------------------------------------------ state

    def initial_state(self, batch_size: int, device: torch.device | str = "cpu") -> Optional[torch.Tensor]:
        n = self._a_state + self._c_state
        if not n:
            return None
        return torch.zeros((batch_size, n), dtype=torch.float32, device=device)

    @property
    def critic_kinds(self) -> list[str]:
        return [h.kind for h in self.critic_heads]

    # ------------------------------------------------------------ forward

    def forward(self, obs, state, mask, privileged=None) -> PolicyOutput:
        a_state = c_state = None
        if state is not None:
            a_state = state[:, : self._a_state] if self._a_state else None
            c_state = state[:, self._a_state:] if self._c_state else None
        ctx, ent, emask, a_new = self.actor_torso(obs, a_state)
        raw = self.actor_head(ctx, ent, emask, _action_map(obs, self.spec.obs_space, self._entity_key)
                              if self.actor_head.needs_entities else None)
        logits = raw.masked_fill(~mask.bool(), NEG_INF)

        out = PolicyOutput(logits=logits, raw_logits=raw)
        c_new = None
        if len(self.critic_heads):
            if self.critic_shared:
                cctx = ctx
            else:
                cctx, _, _, c_new = self.critic_torso(obs, c_state)
            for head, priv in zip(self.critic_heads, self.critic_privileged):
                x = cctx
                if priv:
                    if privileged is None:
                        p = torch.zeros((x.shape[0], self.spec.privileged_dim), device=x.device)
                    else:
                        p = torch.as_tensor(privileged, dtype=torch.float32, device=x.device)
                    x = torch.cat([x, p], -1)
                y = head(x)
                if head.kind == "value":
                    out.value = y
                elif head.kind == "value_vector":
                    out.values = y
                    if out.value is None:
                        out.value = y[:, 0]
                elif head.kind == "q":
                    out.q = y
        for name, h in self.aux_heads.items():
            out.aux[name] = h(ent if self.aux_cfg[name].get("source", "context") == "entities" else ctx)

        if self._a_state or self._c_state:
            parts = [t for t in (a_new, c_new) if t is not None]
            out.state = torch.cat(parts, -1) if parts else None
        return out

    def aux_losses(self, out: PolicyOutput, targets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        losses = {}
        for name, cfg in self.aux_cfg.items():
            if name not in out.aux or name not in targets:
                continue
            pred, tgt = out.aux[name], targets[name]
            w = float(cfg.get("weight", 1.0))
            if cfg.get("loss", "ce") == "ce":
                losses[name] = w * F.cross_entropy(pred.reshape(-1, pred.shape[-1]), tgt.reshape(-1).long(),
                                                   ignore_index=-100)
            else:
                losses[name] = w * F.mse_loss(pred, tgt.float().reshape(pred.shape))
        return losses
