"""Trainer registry for pluggable reinforcement learning algorithms."""

from __future__ import annotations

from typing import Any, Callable, Type
from icecream import RuleConfig
from icecream_rl.algos.base import Trainer

TRAINER_REGISTRY: dict[str, Type[Trainer] | Callable[..., Trainer]] = {}


def register_trainer(name: str) -> Callable[[Any], Any]:
    """Decorator to register a Trainer class or factory function."""

    def decorator(cls_or_fn: Any) -> Any:
        TRAINER_REGISTRY[name.lower()] = cls_or_fn
        return cls_or_fn

    return decorator


def build_trainer(
    spec: str | dict[str, Any],
    model: Any = None,
    rules: RuleConfig | None = None,
    **kwargs: Any,
) -> Trainer:
    """Build a Trainer instance from configuration specification."""
    if isinstance(spec, dict):
        name = spec.get("name", "")
        params = {k: v for k, v in spec.items() if k != "name"}
        params.update(kwargs)
    elif isinstance(spec, str):
        name = spec
        params = kwargs
    else:
        raise TypeError(f"Invalid trainer spec: {type(spec)}")

    name_lower = name.lower()
    if name_lower not in TRAINER_REGISTRY:
        # Lazy import of algorithms if not already registered
        import icecream_rl.algos  # noqa  (registers every trainer)
        import icecream_rl.algos.mappo  # noqa
        import icecream_rl.algos.ppo  # noqa

    if name_lower not in TRAINER_REGISTRY:
        raise KeyError(
            f"Trainer '{name}' not found. Available trainers: {list(TRAINER_REGISTRY.keys())}"
        )

    trainer_cls = TRAINER_REGISTRY[name_lower]
    return trainer_cls(model=model, rules=rules, **params)
