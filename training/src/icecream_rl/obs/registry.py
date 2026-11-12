"""Registry for observation views converting InfoSet to model inputs."""

from __future__ import annotations

from typing import Any, Callable
from icecream import InfoSet

ObsViewFn = Callable[[Any], Any]
OBS_VIEWS: dict[str, ObsViewFn] = {}


def register_obs_view(name: str) -> Callable[[ObsViewFn], ObsViewFn]:
    """Decorator to register an observation view function."""

    def decorator(fn: ObsViewFn) -> ObsViewFn:
        OBS_VIEWS[name] = fn
        return fn

    return decorator


def get_obs_view(name: str) -> ObsViewFn:
    """Retrieve an observation view by name."""
    if name not in OBS_VIEWS:
        raise KeyError(
            f"Observation view '{name}' not found. Available views: {list(OBS_VIEWS.keys())}"
        )
    return OBS_VIEWS[name]
