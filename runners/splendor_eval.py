"""4-player Splendor tables: each candidate plays against 3 copies of each yardstick, every seat in turn.

    python runners/splendor_eval.py                                   the hand-written bot against the yardsticks
    python runners/splendor_eval.py ckpt:runs/x/final.pt "mcts:simulations=64,net=ckpt:runs/x/final.pt"
    python runners/splendor_eval.py --deals 50 --against random ckpt:runs/x/final.pt

Candidates and yardsticks are agent specs (``random``, ``ckpt:PATH``, ``mcts:...``, ``module:Class[:key=value]``).
At equal strength a candidate wins 25% of the tables; the report gives its win rate with a 95% interval, its
mean return and its mean points. The deals are split over the CPU cores (``--jobs``).
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HEURISTIC = "tabletop_games.splendor.bot:HeuristicBot"
SIMPLE = "tabletop_games.splendor.bot:HeuristicBot:depth=1"
YARDSTICKS = ["random", SIMPLE, HEURISTIC]


def _tables(candidate: str, opponent: str, players: int, deals: range, seed: int) -> list[tuple[float, float, int]]:
    """(win share, return, points) for the candidate in every seat rotation of each deal."""
    from tabletop_rl.agents.registry import build_agent
    from tabletop_rl.arena import play_game
    from tabletop_games.splendor import Splendor

    game = Splendor(players)
    me = build_agent(candidate)
    opps = [build_agent(opponent) for _ in range(players - 1)]
    out = []
    for d in deals:
        for seat in range(players):
            lineup = opps[:seat] + [me] + opps[seat:]
            rec = play_game(game, lineup, seed * 1_000_003 + d)
            top = np.flatnonzero(rec.returns == rec.returns.max())
            out.append((1.0 / len(top) if seat in top else 0.0, float(rec.returns[seat]), game.points[seat]))
    return out


def table(candidate: str, opponent: str, players: int = 4, deals: int = 25, seed: int = 0,
          jobs: int = 0) -> dict:
    jobs = jobs or os.cpu_count() or 1
    chunks = [range(i, deals, jobs) for i in range(min(jobs, deals))]
    with ProcessPoolExecutor(len(chunks)) as pool:
        parts = pool.map(_tables, [candidate] * len(chunks), [opponent] * len(chunks), [players] * len(chunks),
                         chunks, [seed] * len(chunks))
        rows = np.array([r for part in parts for r in part])
    win = rows[:, 0].mean()
    return {"candidate": candidate, "against": opponent, "games": len(rows), "win": float(win),
            "win_95": float(1.96 * rows[:, 0].std(ddof=1) / np.sqrt(len(rows))),
            "return": float(rows[:, 1].mean()), "points": float(rows[:, 2].mean())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("candidates", nargs="*", default=[HEURISTIC])
    p.add_argument("--against", nargs="+", default=YARDSTICKS)
    p.add_argument("--players", type=int, default=4)
    p.add_argument("--deals", type=int, default=25, help="each is played once per seat")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=0, help="processes (default: every core)")
    args = p.parse_args()
    print(f"{'candidate':45s} {'against':45s} {'games':>5s} {'win':>12s} {'return':>7s} {'points':>6s}")
    for c in args.candidates:
        for o in args.against:
            r = table(c, o, args.players, args.deals, args.seed, args.jobs)
            print(f"{c[-45:]:45s} {o[-45:]:45s} {r['games']:5d} {r['win']:6.1%} ±{r['win_95']:4.1%} "
                  f"{r['return']:7.3f} {r['points']:6.1f}", flush=True)


if __name__ == "__main__":
    main()
