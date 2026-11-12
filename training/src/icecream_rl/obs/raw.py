"""Raw observation view returning InfoSet unchanged."""

from __future__ import annotations

from icecream import InfoSet
from icecream_rl.obs.registry import register_obs_view


@register_obs_view("raw")
def view_raw(infoset: InfoSet | list[InfoSet]) -> InfoSet | list[InfoSet]:
    """Pass-through view for symbolic bots, heuristics, and search."""
    return infoset
