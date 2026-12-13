"""Swappable network parts: encoders, memory, actor heads, critic heads, and ``ActorCritic``."""

from tabletop_rl.nn.base import ModelSpec, PolicyNet, PolicyOutput
from tabletop_rl.nn.registry import (
    build_model,
    register_actor_head,
    register_critic_head,
    register_encoder,
    register_memory,
    register_model,
)


def __getattr__(name):
    # Lazy access to part classes without importing torch modules eagerly at package import.
    if name == "ActorCritic":
        from tabletop_rl.nn.actor_critic import ActorCritic

        return ActorCritic
    if name == "Encoder":
        from tabletop_rl.nn.encoders import Encoder

        return Encoder
    if name == "Memory":
        from tabletop_rl.nn.memory import Memory

        return Memory
    if name in ("ActorHead", "CriticHead"):
        import tabletop_rl.nn.heads as h

        return getattr(h, name)
    raise AttributeError(name)


__all__ = ["ModelSpec", "PolicyNet", "PolicyOutput", "build_model", "register_encoder", "register_memory",
           "register_actor_head", "register_critic_head", "register_model", "ActorCritic", "Encoder", "Memory",
           "ActorHead", "CriticHead"]
