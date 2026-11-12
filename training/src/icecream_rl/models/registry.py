"""Model registry for neural architectures."""

from __future__ import annotations

from typing import Any, Callable, Type
import torch.nn as nn
from icecream_rl.models.base import PolicyNet

MODEL_REGISTRY: dict[str, Type[PolicyNet] | Callable[..., PolicyNet]] = {}


def register_model(name: str) -> Callable[[Any], Any]:
    def decorator(cls_or_fn: Any) -> Any:
        MODEL_REGISTRY[name] = cls_or_fn
        return cls_or_fn

    return decorator


def build_model(spec: str | dict[str, Any], **kwargs: Any) -> PolicyNet:
    """Build a PolicyNet from specification."""
    if isinstance(spec, dict):
        name = spec.get("name", "")
        params = {k: v for k, v in spec.items() if k != "name"}
        params.update(kwargs)
    elif isinstance(spec, str):
        name = spec
        params = kwargs
    else:
        raise TypeError(f"Invalid model spec: {type(spec)}")

    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Model '{name}' not found. Available models: {list(MODEL_REGISTRY.keys())}"
        )

    return MODEL_REGISTRY[name](**params)
