"""The ``tabletop-rl`` command line.

    tabletop-rl train <config.yaml> [--out DIR] [--resume] [--steps N] ...
    tabletop-rl eval --game GAME --agents A B [...]          one agent per seat, seats rotated
    tabletop-rl tournament --game GAME --agents A B C ...    round robin with ratings
    tabletop-rl exploitability --game GAME --agents A ...    exact NashConv (small games)
    tabletop-rl sweep <sweep.yaml> [--trials N]              random hyperparameter search
    tabletop-rl inspect <checkpoint.pt>
    tabletop-rl league <league.yaml> [--rounds N]            population league of learners
    tabletop-rl league-report <run_dir>
    tabletop-rl bench [--quick]                              throughput and GPU checks on this machine
    tabletop-rl kaggle accounts|bench|submit|status|watch    train on Kaggle GPUs over several accounts
    tabletop-rl games | algos | agents                       what is registered

Agent specs: ``random``, ``mcts:simulations=200``, ``ckpt:runs/x/final.pt``,
``ckpt:runs/x/final.pt#seat1``, ``pkg.module:factory``. ``--game`` takes a
registered name, ``pkg.module:factory``, ``openspiel:<name>``, or a YAML/JSON
mapping such as ``'{id: kuhn_poker, num_players: 3}'``; with a checkpoint agent
it defaults to the checkpoint's game.
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import sys
from typing import Any, Optional

import yaml


def _game(args: argparse.Namespace) -> Any:
    from tabletop_rl.core.registry import game_factory
    from tabletop_rl.experiments.store import game_from_checkpoint, load_config

    if getattr(args, "game", None):
        g = args.game
        if g.endswith((".yaml", ".yml")) and os.path.exists(g):
            return game_factory(load_config(g)["game"])
        parsed = yaml.safe_load(g) if g.strip().startswith("{") else g
        return game_factory(parsed)
    for spec in getattr(args, "agents", []) or []:
        if isinstance(spec, str) and spec.startswith("ckpt:"):
            return game_from_checkpoint(spec)
    print("Pass --game (no checkpoint agent to take it from).", file=sys.stderr)
    sys.exit(2)


def _display(spec: str) -> str:
    if spec.startswith("ckpt:"):
        path, _, sel = spec[5:].partition("#")
        parts = os.path.normpath(path).split(os.sep)
        return "ckpt:" + "/".join(parts[-2:]) + (f"#{sel}" if sel else "")
    return spec


def _unique(specs: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for s in specs:
        d = _display(s)
        seen[d] = seen.get(d, 0) + 1
        out.append(d if seen[d] == 1 else f"{d}_{seen[d]}")
    return out


def _agents(specs: list[str], spec: Any, temperature: Optional[float]) -> dict[str, Any]:
    from tabletop_rl.agents.registry import build_agent
    from tabletop_rl.experiments.store import check_agent_fits

    out = {}
    for s, name in zip(specs, _unique(specs)):
        kw = {"temperature": temperature} if (s.startswith("ckpt:") and temperature is not None) else {}
        a = build_agent(s, **kw)
        try:
            check_agent_fits(a, spec, name)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            sys.exit(2)
        out[name] = a
    return out


# ------------------------------------------------------------------ commands


def handle_train(args: argparse.Namespace) -> None:
    from tabletop_rl.experiments.pipeline import TrainOptions, build_run, train
    from tabletop_rl.experiments.store import load_config

    cfg = load_config(args.config)
    setup = build_run(cfg, device=args.device, seed=args.seed, max_steps=args.steps)
    out = None if args.no_out else (args.out or os.path.join("runs", setup.name))
    opts = TrainOptions.from_config(
        cfg, out_dir=out, resume=args.resume, ckpt_every=args.ckpt_every, eval_every=args.eval_every,
        max_hours=args.max_hours, progress=args.progress, final_output=args.output,
    )
    n_params = sum(p.numel() for m in _models(setup.trainer) for p in m.parameters())
    print(f"Training {setup.name}: {setup.trainer.algo_name} on {setup.trainer.spec.name} "
          f"({setup.trainer.num_players} players), {setup.max_steps:,} steps"
          + (f", {n_params:,} parameters" if n_params else "") + (f". Run directory: {out}" if out else ""),
          flush=True)
    res = train(setup, opts)
    print(f"Stopped: {res.stop_reason} at {res.total_steps:,} steps after {res.elapsed_s:.0f}s."
          + (f" Final checkpoint: {res.final_checkpoint}" if res.final_checkpoint else ""))
    if res.stop_reason.startswith("interrupted") and out:
        print(f"Resume with: tabletop-rl train {args.config} --out {out} --resume")


def _models(trainer: Any) -> list[Any]:
    from tabletop_rl.experiments.pipeline import _policy_models

    return _policy_models(trainer)


def handle_eval(args: argparse.Namespace) -> None:
    from tabletop_rl.arena import evaluate

    make_game = _game(args)
    spec = make_game().spec
    if len(args.agents) != spec.num_players:
        print(f"{spec.name} has {spec.num_players} players, so eval needs {spec.num_players} agents "
              f"(got {len(args.agents)}).", file=sys.stderr)
        sys.exit(2)
    agents = _agents(args.agents, spec, args.temperature)
    print(f"Evaluating on {spec.name}: {args.deals} deals x {spec.num_players} seat rotations")
    res = evaluate(make_game, list(agents.values()), deals=args.deals, seed=args.seed)
    res.names = list(agents)
    print(res.table())


def handle_tournament(args: argparse.Namespace) -> None:
    from tabletop_rl.arena import round_robin

    make_game = _game(args)
    spec = make_game().spec
    agents = _agents(args.agents, spec, args.temperature)
    print(f"{spec.num_players}-player round robin on {spec.name} with {len(agents)} agents")
    res = round_robin(make_game, agents, deals=args.deals, seed=args.seed, tables=args.tables,
                      fixed=[args.fixed] if args.fixed else ())
    print(res.leaderboard())
    if res.payoff is not None:
        print("\nWin rate of row against column:")
        print(res.payoff_table())


def handle_exploitability(args: argparse.Namespace) -> None:
    from tabletop_rl.arena.exploitability import exploitability

    make_game = _game(args)
    spec = make_game().spec
    agents = _agents(args.agents, spec, args.temperature if args.temperature is not None else None)
    print(f"Exact NashConv on {spec.name} (0 = Nash equilibrium):")
    for name, a in agents.items():
        r = exploitability(make_game, a, max_nodes=args.max_nodes)
        print(f"  {name:<36} nash_conv {r.nash_conv:.6f}   exploitability {r.exploitability:.6f}   "
              f"values {[round(float(v), 4) for v in r.on_policy_values]}")


def _set_nested(d: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    for p in parts[:-1]:
        if not isinstance(d.get(p), dict):
            d[p] = {}
        d = d[p]
    d[parts[-1]] = value


def handle_sweep(args: argparse.Namespace) -> None:
    """Random search: ``base_config`` (an experiment config) and ``search_space`` {dotted.key: [choices]}."""
    from tabletop_rl.experiments.pipeline import TrainOptions, build_run, evaluate_trainer, train
    from tabletop_rl.experiments.store import load_config

    raw = load_config(args.config)
    base = raw.get("base_config", raw)
    if isinstance(base, str):
        base = load_config(os.path.join(os.path.dirname(args.config), base))  # next to the sweep config
    space = raw.get("search_space", {})
    against = raw.get("score_against", ["random"])
    rng = random.Random(args.seed)
    steps = args.steps if args.steps is not None else int(base.get("max_steps", 20_000))
    print(f"Sweep: {args.trials} trials x {steps:,} steps over {list(space)}; scored against {against}")
    results = []
    for t in range(args.trials):
        cfg = copy.deepcopy(base)
        params = {k: rng.choice(v) for k, v in space.items()}
        for k, v in params.items():
            _set_nested(cfg, k, v)
        print(f"\n--- Trial {t + 1}/{args.trials}: {params}")
        setup = build_run(cfg, device=args.device, max_steps=steps)
        train(setup, TrainOptions(progress=args.progress, handle_signals=False, ckpt_every=0,
                                  label=f"Trial {t + 1}/{args.trials}"))
        row = evaluate_trainer(setup.trainer, setup.make_game, against, deals=args.eval_deals, seed=42)
        wins = [v for k, v in row.items() if k.endswith("_win")]
        score = sum(wins) / max(1, len(wins))
        print(f"Trial {t + 1}: mean win rate {score:.3f}")
        results.append((score, t + 1, params))
    results.sort(key=lambda r: -r[0])
    print("\n| rank | trial | mean win rate | parameters |\n|---:|---:|---:|:---|")
    for rank, (score, t, params) in enumerate(results, 1):
        print(f"| {rank} | {t} | {score:.3f} | " + ", ".join(f"{k}={v}" for k, v in params.items()) + " |")


def handle_inspect(args: argparse.Namespace) -> None:
    from tabletop_rl.experiments.store import checkpoint_info

    info = checkpoint_info(args.checkpoint)
    print(info.describe())
    for i, name in enumerate(info.policy_names):
        sel = f"ckpt:{info.path}" if len(info.policy_names) == 1 else f"ckpt:{info.path}#{name}"
        print(f"  [{i}] {name}: agent spec {sel}")


def handle_league(args: argparse.Namespace) -> None:
    from tabletop_rl.experiments.store import load_config
    from tabletop_rl.opponents.population import PopulationLeague

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    block = dict(cfg.get("league") or {})
    if args.parallel:
        block["parallel"] = True
    for key in ("print_every", "checkpoint_every", "budget_per_learner"):
        v = getattr(args, key)
        if v is not None:
            block[key] = v
    cfg["league"] = block
    out = args.out or os.path.join("runs", cfg.get("name", "league"))
    league = PopulationLeague(cfg, out_dir=out, resume=args.resume, device=args.device)
    print(f"League {cfg.get('name', 'league')!r}: {len(league.learners)} learners "
          f"({', '.join(f'{l.id}={l.algo}' for l in league.learners)}), anchors {list(league.anchors)}, "
          f"{league.num_players}-player tables. Run directory: {out}", flush=True)
    try:
        league.run(max_rounds=args.rounds, max_hours=args.max_hours)
    finally:
        league.close()


def handle_league_report(args: argparse.Namespace) -> None:
    from tabletop_rl.opponents.report import write_report

    if not os.path.exists(os.path.join(args.run_dir, "state.json")):
        print(f"{args.run_dir} is not a league run directory (no state.json).", file=sys.stderr)
        sys.exit(1)
    print(f"Wrote {write_report(args.run_dir, out=args.out, recent_games=args.recent)}")


def handle_list(args: argparse.Namespace) -> None:
    if args.cmd == "games":
        from tabletop_rl.core.registry import registered_games

        names = registered_games()
        extra = "  (also: <adapter>:<name> such as openspiel:<name>, and pkg.module:factory)"
    elif args.cmd == "algos":
        from tabletop_rl.algos.registry import TRAINER_REGISTRY, trainer_class

        trainer_class("ppo")
        names = sorted(TRAINER_REGISTRY)
        extra = ""
    else:
        import tabletop_rl.agents  # noqa: F401
        from tabletop_rl.agents.registry import AGENT_REGISTRY

        names = sorted(AGENT_REGISTRY)
        extra = "  (also: ckpt:PATH[#policy], pkg.module:factory)"
    print("\n".join(names) + ("\n" + extra if extra else ""))


# ------------------------------------------------------------------ parser


def _match_args(p: argparse.ArgumentParser, deals: int) -> None:
    p.add_argument("--game", default=None, help="Game (name, pkg.mod:factory, openspiel:NAME, YAML mapping or config)")
    p.add_argument("--agents", nargs="+", required=True, help="Agent specs")
    p.add_argument("--deals", type=int, default=deals, help="Deals per matchup (each replayed with seats rotated)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=None,
                   help="Sampling temperature for checkpoint agents (default: the algorithm's own)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tabletop-rl", description="Reinforcement learning for tabletop games")
    sub = parser.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="Train from an experiment config")
    t.add_argument("config")
    t.add_argument("--out", default=None, help="Run directory (default runs/<name>)")
    t.add_argument("--no-out", action="store_true", help="Write nothing (no checkpoints, no resume)")
    t.add_argument("--resume", action="store_true", help="Continue from <out>/ckpt_latest.pt")
    t.add_argument("--steps", type=int, default=None, help="Override max_steps (a total, not an increment)")
    t.add_argument("--seed", type=int, default=None)
    t.add_argument("--device", default="auto", help="auto (GPU if visible), cpu, cuda, cuda:N")
    t.add_argument("--ckpt-every", type=int, default=None)
    t.add_argument("--eval-every", type=int, default=None)
    t.add_argument("--max-hours", type=float, default=None)
    t.add_argument("--progress", choices=["auto", "bar", "log", "none"], default=None)
    t.add_argument("--output", default=None, help="Also write the final checkpoint here")
    t.set_defaults(func=handle_train)

    e = sub.add_parser("eval", help="One agent per seat, seats rotated")
    _match_args(e, 100)
    e.set_defaults(func=handle_eval)

    r = sub.add_parser("tournament", help="Round robin with ratings")
    _match_args(r, 30)
    r.add_argument("--tables", type=int, default=None, help="n-player games: sample this many tables")
    r.add_argument("--fixed", default=None, help="n-player games: agent name whose rating is pinned at 25")
    r.set_defaults(func=handle_tournament)

    x = sub.add_parser("exploitability", help="Exact NashConv of agents (small games with clone + chance)")
    _match_args(x, 0)
    x.add_argument("--max-nodes", type=int, default=5_000_000)
    x.set_defaults(func=handle_exploitability)

    s = sub.add_parser("sweep", help="Random hyperparameter search")
    s.add_argument("config")
    s.add_argument("--trials", type=int, default=4)
    s.add_argument("--steps", type=int, default=None)
    s.add_argument("--eval-deals", type=int, default=20)
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--device", default="auto", help="auto (GPU if visible), cpu, cuda, cuda:N")
    s.add_argument("--progress", choices=["auto", "bar", "log", "none"], default="auto")
    s.set_defaults(func=handle_sweep)

    i = sub.add_parser("inspect", help="What a checkpoint holds and how to load each policy")
    i.add_argument("checkpoint")
    i.set_defaults(func=handle_inspect)

    lg = sub.add_parser("league", help="Population league: several learners trained against each other")
    lg.add_argument("config")
    lg.add_argument("--out", default=None)
    lg.add_argument("--resume", action="store_true")
    lg.add_argument("--rounds", type=int, default=None)
    lg.add_argument("--max-hours", type=float, default=None)
    lg.add_argument("--parallel", action="store_true", help="Run learners in worker processes")
    lg.add_argument("--seed", type=int, default=None)
    lg.add_argument("--device", default="auto", help="auto (GPU if visible), cpu, cuda, cuda:N")
    lg.add_argument("--print-every", type=int, default=None, dest="print_every")
    lg.add_argument("--checkpoint-every", type=int, default=None, dest="checkpoint_every")
    lg.add_argument("--budget-per-learner", type=int, default=None, dest="budget_per_learner")
    lg.set_defaults(func=handle_league)

    rp = sub.add_parser("league-report", help="HTML report of a league run")
    rp.add_argument("run_dir")
    rp.add_argument("--out", default=None)
    rp.add_argument("--recent", type=int, default=2000)
    rp.set_defaults(func=handle_league_report)

    b = sub.add_parser("bench", help="Time training on this machine (run it on the GPU you will train on)")
    b.add_argument("--device", default="auto")
    b.add_argument("--quick", action="store_true", help="Smaller budgets: under a minute")
    b.add_argument("--workers", type=int, default=0, help="AlphaZero self-play workers to try (default: CPUs - 1)")
    b.add_argument("--game", default="connect_four", help="Board game for the CNN, PPO and AlphaZero timings")
    b.add_argument("--small-game", default="kuhn_poker", help="Small hidden-information game for MAPPO/NFSP/Deep CFR")
    b.set_defaults(func=lambda a: __import__("tabletop_rl.experiments.bench", fromlist=["run"]).run(
        a.device, a.quick, a.workers, a.game, a.small_game))

    from . import kaggle
    kaggle.add_parser(sub)
    sub.choices["kaggle"].set_defaults(func=kaggle.main)

    for name, help_ in (("games", "Registered games"), ("algos", "Registered algorithms"),
                        ("agents", "Registered agents")):
        sub.add_parser(name, help=help_).set_defaults(func=handle_list)
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
