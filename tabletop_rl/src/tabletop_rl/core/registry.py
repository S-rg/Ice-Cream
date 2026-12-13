"""Name -> game factory registry, so configs can say ``game: {id: connect_four}``."""

from __future__ import annotations

import importlib
from typing import Any, Callable, Mapping, Union

from tabletop_rl.core.game import Game

GAME_REGISTRY: dict[str, Callable[..., Game]] = {}


def register_game(name: str, factory: Callable[..., Game] | None = None):
    """Register a game factory. Usable as ``register_game("x", Cls)`` or as a decorator."""

    def deco(f: Callable[..., Game]) -> Callable[..., Game]:
        GAME_REGISTRY[name] = f
        return f

    return deco(factory) if factory is not None else deco


def _resolve(name: str) -> Callable[..., Game]:
    if name in GAME_REGISTRY:
        return GAME_REGISTRY[name]
    import tabletop_rl.games  # noqa: F401  (registers the bundled games)

    if name in GAME_REGISTRY:
        return GAME_REGISTRY[name]
    if name.startswith("openspiel:"):
        from tabletop_rl.adapters.openspiel import OpenSpielGame

        spiel_name = name.split(":", 1)[1]
        return lambda **kw: OpenSpielGame(spiel_name, **kw)
    if ":" in name:
        mod, attr = name.split(":", 1)
        return getattr(importlib.import_module(mod), attr)
    raise KeyError(f"Unknown game {name!r}. Registered: {sorted(GAME_REGISTRY)}; "
                   "or use 'package.module:factory' or 'openspiel:<game>'.")


def make(name: str, **kwargs: Any) -> Game:
    """Build a game by registered name, ``"pkg.mod:factory"`` path or ``"openspiel:<name>"``."""
    return _resolve(name)(**kwargs)


GameConfig = Union[str, Mapping[str, Any], Callable[[], Game]]


def game_factory(cfg: GameConfig) -> Callable[[], Game]:
    """A zero-argument factory from a name, ``{id, kwargs}`` / ``{id, **kwargs}`` dict, or callable."""
    if callable(cfg) and not isinstance(cfg, (str, Mapping)):
        return cfg  # type: ignore[return-value]
    if isinstance(cfg, str):
        name, kwargs = cfg, {}
    else:
        cfg = dict(cfg)
        name = cfg.pop("id")
        kwargs = dict(cfg.pop("kwargs", {}) or {})
        kwargs.update(cfg)
    factory = _resolve(name)
    return lambda: factory(**kwargs)


def game_id(cfg: GameConfig) -> str:
    if isinstance(cfg, str):
        return cfg
    if isinstance(cfg, Mapping):
        return str(cfg.get("id"))
    return getattr(cfg, "__name__", "custom")
