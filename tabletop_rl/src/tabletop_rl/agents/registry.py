"""Agent specs: strings or dicts that build agents.

- ``"random"``, ``"first_legal"``, any registered name
- ``"name:key=value,key=value"`` (e.g. ``"mcts:simulations=200"``)
- ``"ckpt:runs/x/final.pt"`` (one policy) or ``"ckpt:runs/x/final.pt#seat2"`` / ``#learner_id``
- ``{"name": "mcts", "simulations": 200, "net": "ckpt:runs/x/final.pt"}``
- ``"pkg.module:factory"`` for your own agents (imported and called with the params)
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

from tabletop_rl.agents.base import Agent

AGENT_REGISTRY: dict[str, Callable[..., Agent]] = {}


def register_agent(name: str) -> Callable[[Any], Any]:
    def deco(obj: Any) -> Any:
        AGENT_REGISTRY[name] = obj
        return obj

    return deco


def _parse_value(v: str) -> Any:
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def parse_spec(spec: str | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if isinstance(spec, dict):
        d = dict(spec)
        return d.pop("name"), d
    if spec.startswith("ckpt:"):
        return "ckpt", {"path": spec.split(":", 1)[1]}
    name, params = spec, {}
    if ":" in spec and "=" in spec.split(":", 1)[1]:
        name, rest = spec.split(":", 1)
        for item in rest.split(","):
            k, v = item.split("=", 1)
            params[k.strip()] = _parse_value(v.strip())
    return name, params


def build_agent(spec: str | dict[str, Any], **kwargs: Any) -> Agent:
    """Build an agent from a spec. ``kwargs`` (e.g. ``device``, ``temperature``) go to the factory."""
    import tabletop_rl.agents  # noqa: F401  (registers built-ins)

    if isinstance(spec, Agent):
        return spec
    name, params = parse_spec(spec)
    params.update(kwargs)
    if name == "ckpt":
        from tabletop_rl.experiments.store import load_agent

        return load_agent(params.pop("path"), **params)
    if name in AGENT_REGISTRY:
        factory = AGENT_REGISTRY[name]
    elif "." in name and ":" not in name and isinstance(spec, str) and ":" in spec:
        mod, attr = spec.split(":", 1)
        factory = getattr(importlib.import_module(mod), attr)
        params = dict(kwargs)
    else:
        raise KeyError(f"Unknown agent {name!r}; registered: {sorted(AGENT_REGISTRY)}")
    agent = factory(**_accepted(factory, params))
    if not getattr(agent, "name", ""):
        agent.name = spec if isinstance(spec, str) else name
    return agent


def _accepted(factory: Callable[..., Any], params: dict[str, Any]) -> dict[str, Any]:
    """Drop generic kwargs (device, temperature) a factory does not take."""
    import inspect

    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return params
    if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
        return params
    return {k: v for k, v in params.items() if k in sig.parameters or k not in ("device", "temperature")}
