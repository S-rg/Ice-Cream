"""Agent registry and factory."""

from __future__ import annotations

from typing import Any, Callable, Type
from icecream_rl.agents.base import Agent

AGENT_REGISTRY: dict[str, Type[Agent] | Callable[..., Agent]] = {}


def register_agent(name: str) -> Callable[[Any], Any]:
    def decorator(cls_or_fn: Any) -> Any:
        AGENT_REGISTRY[name] = cls_or_fn
        return cls_or_fn

    return decorator


def build_agent(spec: str | dict[str, Any], **kwargs: Any) -> Agent:
    """Build an agent instance from spec string or dict.

    Supports:
    - simple names: "random", "heuristic", "card_counting"
    - param string: "ismcts:n=100"
    - checkpoint: "ckpt:runs/ppo_checkpoint.pt"
    - one seat of a per-seat checkpoint: "ckpt:runs/x/ckpt_latest.pt#seat2"
    - dict config: {"name": "heuristic", ...}
    """
    if isinstance(spec, dict):
        name = spec.get("name", "")
        params = {k: v for k, v in spec.items() if k != "name"}
        params.update(kwargs)
    elif isinstance(spec, str):
        if spec.startswith("ckpt:"):
            # Load checkpoint agent
            path = spec.split(":", 1)[1]
            from icecream_rl.experiments.store import load_agent_checkpoint

            return load_agent_checkpoint(path, **kwargs)
        if ":" in spec:
            name, param_str = spec.split(":", 1)
            params = {}
            for item in param_str.split(","):
                if "=" in item:
                    k, v = item.split("=", 1)
                    try:
                        params[k] = int(v) if v.isdigit() else float(v)
                    except ValueError:
                        params[k] = v
            params.update(kwargs)
        else:
            name = spec
            params = kwargs
    else:
        raise TypeError(f"Invalid agent spec type: {type(spec)}")

    if name not in AGENT_REGISTRY:
        raise KeyError(
            f"Agent '{name}' not found. Available: {list(AGENT_REGISTRY.keys())}"
        )

    factory = AGENT_REGISTRY[name]
    return factory(**params)
