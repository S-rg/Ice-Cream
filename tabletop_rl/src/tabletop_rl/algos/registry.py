"""Name -> trainer registry."""

from __future__ import annotations

from typing import Any, Callable

TRAINER_REGISTRY: dict[str, Any] = {}


def register_trainer(name: str) -> Callable[[Any], Any]:
    def deco(obj: Any) -> Any:
        TRAINER_REGISTRY[name.lower()] = obj
        return obj

    return deco


def trainer_class(name: str) -> Any:
    if name.lower() not in TRAINER_REGISTRY:
        import tabletop_rl.algos  # noqa: F401  (registers every built-in trainer)
    try:
        return TRAINER_REGISTRY[name.lower()]
    except KeyError:
        raise KeyError(f"Unknown algorithm {name!r}; registered: {sorted(TRAINER_REGISTRY)}") from None


def build_trainer(algo_cfg: dict[str, Any] | str, make_game: Any, **kwargs: Any) -> Any:
    """Build a trainer from an ``algo:`` block (``{name: ppo, lr: ...}``) and a game factory."""
    cfg = {"name": algo_cfg} if isinstance(algo_cfg, str) else dict(algo_cfg)
    cls = trainer_class(cfg.pop("name"))
    cfg.update(kwargs)
    return cls(make_game, **cfg)
