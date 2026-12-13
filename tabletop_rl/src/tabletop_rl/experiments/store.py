"""Checkpoints and configs on disk.

A checkpoint (written by :meth:`tabletop_rl.algos.base.Trainer.save_checkpoint`)
holds a manifest, the playable policies and the trainer's own state. Agents load
from it with ``ckpt:PATH`` specs; ``ckpt:PATH#NAME`` picks one policy by name
(``policy``, ``seat2``, a league learner id...) or index when there are several.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import yaml

from tabletop_rl.agents.base import Agent


def config_roots() -> list[str]:
    """Folders of packages that ship configs (entry point group ``tabletop_rl.configs``)."""
    import importlib.util
    from importlib.metadata import entry_points

    roots = []
    for ep in entry_points(group="tabletop_rl.configs"):
        spec = importlib.util.find_spec(ep.value)
        if spec is not None and spec.submodule_search_locations:
            roots.append(list(spec.submodule_search_locations)[0])
    return roots


def resolve_config(path: str) -> str:
    """``path`` if it exists, else a config shipped by a game package: ``connect_four/ppo.yaml`` is
    ``<package>/connect_four/configs/ppo.yaml``."""
    if os.path.exists(path):
        return path
    game, _, file = path.partition("/")
    for root in config_roots():
        for cand in (os.path.join(root, game, "configs", file), os.path.join(root, path)):
            if file and os.path.exists(cand):
                return cand
    raise FileNotFoundError(f"No config {path!r} here or in an installed game package ({config_roots()})")


def load_config(path: str) -> dict[str, Any]:
    with open(resolve_config(path), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_ckpt_spec(spec: str) -> tuple[str, Optional[str]]:
    """``"runs/x/final.pt#seat1"`` -> ``("runs/x/final.pt", "seat1")``."""
    if spec.startswith("ckpt:"):
        spec = spec[5:]
    if "#" in spec:
        path, sel = spec.rsplit("#", 1)
        return path, sel
    return spec, None


def read_checkpoint(path: str, device: str = "cpu") -> dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"No checkpoint at {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "manifest" not in ckpt or "policies" not in ckpt:
        raise ValueError(f"{path} is not a tabletop-rl checkpoint")
    return ckpt


@dataclass
class CheckpointInfo:
    path: str
    manifest: dict[str, Any]
    policies: list[dict[str, Any]]  # name, kind, temperature (no weights)

    @property
    def algo_name(self) -> str:
        return self.manifest.get("algo_name", "?")

    @property
    def policy_names(self) -> list[str]:
        return [p["name"] for p in self.policies]

    def describe(self) -> str:
        m = self.manifest
        spec = m.get("spec", {})
        lines = [
            f"checkpoint     {self.path}",
            f"algorithm      {self.algo_name}",
            f"game           {m.get('game_id')}  ({spec.get('name')}, {spec.get('num_players')} players, "
            f"{spec.get('num_actions')} actions, spec {m.get('spec_hash')})",
            f"total steps    {m.get('total_steps', 0):,}",
            f"library        tabletop-rl {m.get('library_version')}, format {m.get('format_version')}",
            "policies       " + ", ".join(f"{p['name']} ({p['kind']})" for p in self.policies),
        ]
        if m.get("game_config") is not None:
            lines.append(f"game config    {m['game_config']}")
        if m.get("hparams"):
            lines.append("hparams        " + ", ".join(f"{k}={v}" for k, v in m["hparams"].items()))
        return "\n".join(lines)


def checkpoint_info(path: str) -> CheckpointInfo:
    ckpt = read_checkpoint(parse_ckpt_spec(path)[0])
    pols = [{k: v for k, v in p.items() if k in ("name", "kind", "temperature")} for p in ckpt["policies"]]
    return CheckpointInfo(parse_ckpt_spec(path)[0], ckpt["manifest"], pols)


def select_policy(policies: list[dict[str, Any]], selector: Optional[str | int], path: str = "") -> dict[str, Any]:
    if selector is None:
        if len(policies) == 1:
            return policies[0]
        names = [p["name"] for p in policies]
        raise ValueError(f"{path} holds {len(policies)} policies ({', '.join(names)}); pick one with "
                         f"ckpt:{path}#NAME")
    for p in policies:
        if p["name"] == str(selector):
            return p
    try:
        return policies[int(selector)]
    except (ValueError, IndexError):
        raise ValueError(f"{path} has no policy {selector!r}; it has {[p['name'] for p in policies]}") from None


def load_agent(path: str, temperature: Optional[float] = None, device: str = "cpu", policy: Optional[str] = None,
               seat: Optional[int] = None, **_: Any) -> Agent:
    """The agent for one policy of a checkpoint (see the module docstring)."""
    from tabletop_rl.algos.base import agent_from_policy

    file, sel = parse_ckpt_spec(path)
    sel = policy if policy is not None else (sel if sel is not None else seat)
    ckpt = read_checkpoint(file, device)
    pols = ckpt["policies"]
    if sel is None and len(pols) > 1 and all(p["name"] == f"seat{i}" for i, p in enumerate(pols)):
        # One policy per seat: play whichever one belongs to the seat it sits in.
        from tabletop_rl.agents.base import SeatAgent

        agent = SeatAgent([agent_from_policy(p, temperature=temperature, device=device) for p in pols],
                          name=os.path.basename(file))
        agent.spec_hash = ckpt["manifest"].get("spec_hash")
        return agent
    entry = select_policy(ckpt["policies"], sel, file)
    agent = agent_from_policy(entry, temperature=temperature, device=device)
    agent.name = os.path.basename(file) + ("" if len(ckpt["policies"]) == 1 else f"#{entry['name']}")
    agent.spec_hash = ckpt["manifest"].get("spec_hash")
    return agent


def load_agents(path: str, temperature: Optional[float] = None, device: str = "cpu") -> list[Agent]:
    """One agent per policy in the checkpoint."""
    file, _ = parse_ckpt_spec(path)
    n = len(read_checkpoint(file)["policies"])
    return [load_agent(file, temperature, device, seat=i) for i in range(n)]


def check_agent_fits(agent: Any, spec: Any, name: str = "agent") -> None:
    """Refuse a checkpoint agent trained on a game with another spec (layouts would not match)."""
    h = getattr(agent, "spec_hash", None)
    if h is not None and h != spec.spec_hash():
        raise ValueError(f"{name} was trained on game spec {h}, but this game is {spec.spec_hash()} "
                         f"({spec.name}): observation or action layouts differ")


def game_from_checkpoint(path: str) -> Callable[[], Any]:
    """The game factory a checkpoint was trained on (needs the ``game:`` block in its manifest)."""
    from tabletop_rl.core.registry import game_factory

    m = read_checkpoint(parse_ckpt_spec(path)[0])["manifest"]
    cfg = m.get("game_config") or m.get("game_id")
    if cfg in (None, "custom"):
        raise ValueError(f"{path} does not record its game; pass --game")
    return game_factory(cfg)
