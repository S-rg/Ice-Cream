"""Playing games between agents, and seat-rotated evaluation."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from tabletop_rl.agents.base import Agent, DecisionContext
from tabletop_rl.core.game import CHANCE, Game


@dataclass
class GameRecord:
    seed: int
    returns: np.ndarray
    actions: list[tuple[int, int]] = field(default_factory=list)  # (player, action); chance as (-1, outcome)
    agents: list[str] = field(default_factory=list)


def play_game(game: Game, agents: Sequence[Agent], seed: int = 0, record: bool = False,
              max_steps: int = 1_000_000) -> GameRecord:
    """Play one game. ``agents[p]`` plays player ``p``. Agents are reset first."""
    rng = np.random.default_rng(seed)
    game.reset(seed)
    spec = game.spec
    for p, a in enumerate(agents):
        a.reset(p, spec, int(rng.integers(0, 2**31 - 1)))
    chance_rng = np.random.default_rng(seed + 7919)  # same deals for the same seed, whoever plays
    actions: list[tuple[int, int]] = []
    steps = 0
    while not game.is_terminal():
        p = game.current_player()
        if p == CHANCE:
            outs = game.chance_outcomes()
            probs = np.asarray([pr for _, pr in outs], dtype=np.float64)
            o = outs[int(chance_rng.choice(len(outs), p=probs / probs.sum()))][0]
            game.apply_chance(o)
            if record:
                actions.append((CHANCE, int(o)))
            continue
        agent = agents[p]
        mask = game.legal_mask()
        ctx = DecisionContext(p, spec, agent.rng, game if agent.caps.needs_game else None)
        a = int(agent.act(game.observation(p), mask, ctx))
        if not mask[a]:
            raise RuntimeError(f"{getattr(agent, 'name', agent)} chose illegal action {a}")
        game.step(a)
        if record:
            actions.append((p, a))
        steps += 1
        if steps > max_steps:
            raise RuntimeError("game exceeded max_steps")
    return GameRecord(seed, np.asarray(game.returns(), dtype=np.float32), actions,
                      [getattr(a, "name", type(a).__name__) for a in agents])


@dataclass
class EvalResult:
    names: list[str]
    mean_return: np.ndarray  # per agent
    win_rate: np.ndarray  # per agent; a shared first place splits the win
    games: int
    per_seat_return: np.ndarray  # [agent, seat]

    def table(self) -> str:
        rows = [f"{'agent':28s} {'win rate':>9s} {'mean return':>12s}"]
        order = np.argsort(-self.win_rate)
        for i in order:
            rows.append(f"{self.names[i]:28s} {self.win_rate[i]:9.3f} {self.mean_return[i]:12.4f}")
        return "\n".join(rows)


def evaluate(make_game: Callable[[], Game], agents: Sequence[Agent | str | dict], deals: int = 50, seed: int = 0,
             rotate: bool = True) -> EvalResult:
    """Every deal is replayed once per seat rotation, so each agent sits in every seat on every deal."""
    from tabletop_rl.agents.registry import build_agent

    agents = [build_agent(a) if isinstance(a, (str, dict)) else a for a in agents]  # specs allowed
    game = make_game()
    n = game.spec.num_players
    if len(agents) != n:
        raise ValueError(f"{game.spec.name} has {n} players; got {len(agents)} agents")
    names = _unique([getattr(a, "name", "") or type(a).__name__ for a in agents])
    totals = np.zeros(n)
    wins = np.zeros(n)
    seat_tot = np.zeros((n, n))
    seat_cnt = np.zeros((n, n))
    games = 0
    rotations = range(n) if rotate else range(1)
    for d in range(deals):
        deal_seed = seed * 1_000_003 + d
        for r in rotations:
            seating = [(s + r) % n for s in range(n)]  # seat s -> agent seating[s]
            rec = play_game(game, [agents[i] for i in seating], deal_seed)
            best = rec.returns.max()
            top = np.flatnonzero(rec.returns == best)
            for s, ai in enumerate(seating):
                totals[ai] += rec.returns[s]
                seat_tot[ai, s] += rec.returns[s]
                seat_cnt[ai, s] += 1
                if s in top:
                    wins[ai] += 1.0 / len(top)
            games += 1
    return EvalResult(names, totals / games, wins / games, games, seat_tot / np.maximum(seat_cnt, 1))


def head_to_head(make_game: Callable[[], Game], agent: Agent, opponent: Agent, deals: int = 50,
                 seed: int = 0) -> EvalResult:
    """``agent`` in one seat, ``opponent`` (copied) in every other seat, all rotations."""
    n = make_game().spec.num_players
    lineup = [agent] + [opponent.copy() for _ in range(n - 1)]
    return evaluate(make_game, lineup, deals, seed)


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for nm in names:
        seen[nm] = seen.get(nm, 0) + 1
        out.append(nm if seen[nm] == 1 else f"{nm}_{seen[nm]}")
    return out
