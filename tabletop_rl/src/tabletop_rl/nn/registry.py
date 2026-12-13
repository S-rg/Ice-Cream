"""Registries of swappable network parts, and ``build_model``.

Every part is registered by name and chosen in config, so you can add your own
without touching the library::

    from tabletop_rl.nn import register_encoder, Encoder

    @register_encoder("my_board")
    class MyBoard(Encoder):
        def __init__(self, space, out_dim=256): ...
"""

from __future__ import annotations

from typing import Any, Callable

ENCODERS: dict[str, Any] = {}
MEMORIES: dict[str, Any] = {}
ACTOR_HEADS: dict[str, Any] = {}
CRITIC_HEADS: dict[str, Any] = {}
MODELS: dict[str, Any] = {}


def _register(table: dict[str, Any], kind: str) -> Callable[[str], Callable[[Any], Any]]:
    def register(name: str) -> Callable[[Any], Any]:
        def deco(obj: Any) -> Any:
            table[name.lower()] = obj
            return obj

        return deco

    register.__doc__ = f"Register a {kind} under ``name``."
    return register


register_encoder = _register(ENCODERS, "encoder")
register_memory = _register(MEMORIES, "memory")
register_actor_head = _register(ACTOR_HEADS, "actor head")
register_critic_head = _register(CRITIC_HEADS, "critic head")
register_model = _register(MODELS, "whole model")


def lookup(table: dict[str, Any], kind: str, name: str) -> Any:
    _load_builtins()
    try:
        return table[name.lower()]
    except KeyError:
        raise KeyError(f"Unknown {kind} {name!r}; registered: {sorted(table)}") from None


_loaded = False


def _load_builtins() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    import tabletop_rl.nn.actor_critic  # noqa: F401
    import tabletop_rl.nn.encoders  # noqa: F401
    import tabletop_rl.nn.heads  # noqa: F401
    import tabletop_rl.nn.memory  # noqa: F401
    import tabletop_rl.nn.zoo  # noqa: F401


def build_model(cfg: dict[str, Any] | None, spec: Any) -> Any:
    """Build a network from a ``model:`` config block for a game spec (or ModelSpec).

    ``name`` picks a whole-model class (default ``actor_critic``); the rest of the
    block is passed to it.
    """
    from tabletop_rl.core.game import GameSpec
    from tabletop_rl.nn.base import ModelSpec

    mspec = ModelSpec.from_game(spec) if isinstance(spec, GameSpec) else spec
    cfg = dict(cfg or {})
    name = cfg.pop("name", "actor_critic")
    cls = lookup(MODELS, "model", name)
    model = cls(mspec, **cfg)
    model.model_cfg = {"name": name, **cfg}
    model.spec = mspec
    return model
