"""Play against trained agents in the Ice Cream visualizer.

Starts the game package's visualizer with trained checkpoints added to the
seat types in its "New Game" dialog, next to Human, Heuristic Bot and Random Bot::

    # every run under ./runs (final.pt / ckpt_latest.pt, one entry per seat)
    python -m icecream_rl.play

    # or name agents explicitly (any agent spec works)
    python -m icecream_rl.play \\
        --agent "4p seat 2=ckpt:runs/mappo_4p_hetero/ckpt_latest.pt#seat2" \\
        --agent "nfsp=ckpt:runs/nfsp_2p/final.pt"

A checkpoint can only sit at a table with the player count and slot count it
was trained for; picking one for another table shows the reason in the UI.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

from icecream import RuleConfig


class AgentPlayer:
    """Adapts a library Agent to the game's Player protocol for the visualizer."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        self.agent.reset(seat, rules, seed)

    def act(self, infoset: Any, mask: np.ndarray) -> int:
        return int(self.agent.act_player(infoset, mask))

    def observe(self, event: Any) -> None:
        self.agent.observe(event)


def make_factory(spec: str, temperature: Optional[float], device: str):
    """A visualizer seat factory that loads ``spec`` fresh for each seat."""
    from icecream_rl.agents.registry import build_agent
    from icecream_rl.experiments.store import check_agent_fits

    def factory(seat: int, rules: RuleConfig, seed: int) -> AgentPlayer:
        kwargs: dict[str, Any] = {}
        if spec.startswith("ckpt:"):
            kwargs["device"] = device
            if temperature is not None:
                kwargs["temperature"] = temperature
        agent = build_agent(spec, **kwargs)
        check_agent_fits(agent, rules)
        player = AgentPlayer(agent)
        player.reset(seat, rules, seed)
        return player

    return factory


def scan_runs(runs_dir: str) -> list[tuple[str, str]]:
    """(label, spec) for every seat of every run's final.pt / ckpt_latest.pt."""
    from icecream_rl.experiments.store import checkpoint_info

    found: list[tuple[str, str]] = []
    root = Path(runs_dir)
    if not root.is_dir():
        return found
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        for name in ("final.pt", "ckpt_latest.pt"):
            path = run / name
            if not path.exists():
                continue
            try:
                info = checkpoint_info(str(path))
            except Exception as exc:
                print(f"skipping {path}: {exc}")
                break
            for k in range(info.num_policies):
                sel = f"#seat{k}" if info.num_policies > 1 else ""
                label = f"{run.name} ({info.algo_name}, {name}{sel})"
                found.append((label, f"ckpt:{path}{sel}"))
            break  # prefer final.pt over ckpt_latest.pt for the same run
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description="Play against trained agents in the visualizer.")
    ap.add_argument(
        "--agent", action="append", default=[], metavar="LABEL=SPEC",
        help="Offer an agent spec as a seat type (repeatable), e.g. "
        "'best=ckpt:runs/x/final.pt#seat1'",
    )
    ap.add_argument(
        "--runs-dir", default="runs",
        help="Also offer every run's final.pt/ckpt_latest.pt found here (default: runs)",
    )
    ap.add_argument("--no-scan", action="store_true", help="Do not scan --runs-dir")
    ap.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature for checkpoint agents (default: 1 for NFSP/CFR, else 0)",
    )
    ap.add_argument("--device", default="cpu", help="Torch device for checkpoint agents")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--saved-dir", type=Path, default=Path.cwd() / "saved_games",
        help="Directory for saved replays (default: ./saved_games)",
    )
    ap.add_argument("--open-browser", action="store_true")
    args = ap.parse_args()

    from icecream.visualizer.server import register_player_type, start_server

    entries: list[tuple[str, str]] = []
    for item in args.agent:
        if "=" not in item:
            ap.error(f"--agent expects LABEL=SPEC, got '{item}'")
        label, spec = item.split("=", 1)
        entries.append((label.strip(), spec.strip()))
    if not args.no_scan:
        entries += scan_runs(args.runs_dir)

    for k, (label, spec) in enumerate(entries):
        register_player_type(f"agent:{k}", label, make_factory(spec, args.temperature, args.device))
    if entries:
        print("Trained agents offered in the New Game dialog:")
        for label, spec in entries:
            print(f"  - {label}: {spec}")
    else:
        print(
            f"No trained agents found (looked in '{os.path.abspath(args.runs_dir)}'). "
            "Pass --agent LABEL=SPEC to add some."
        )

    server = start_server(
        host=args.host, port=args.port, saved_games_dir=args.saved_dir,
        open_browser=args.open_browser,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping visualizer.")
        server.server_close()


if __name__ == "__main__":
    main()
