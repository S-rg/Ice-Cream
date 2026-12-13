"""CLI runner for training, evaluation, tournaments, sweeps and checkpoint inspection.

    python -m icecream_rl.experiments.run train <config.yaml> [options]
    python -m icecream_rl.experiments.run eval --agents A B [C D] [options]
    python -m icecream_rl.experiments.run tournament --agents A B C ... [options]
    python -m icecream_rl.experiments.run sweep <sweep.yaml> [options]
    python -m icecream_rl.experiments.run inspect <checkpoint.pt>
    python -m icecream_rl.experiments.run league <league.yaml> [options]

Training goes through :mod:`icecream_rl.experiments.pipeline`; see the README
for every option and config key.
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import sys
from typing import Any

from icecream import ActionLayout, RuleConfig
from icecream_rl.agents.base import Agent
from icecream_rl.agents.registry import build_agent
from icecream_rl.arena.arena import Arena
from icecream_rl.arena.benchmarks import get_benchmark_rules, list_benchmark_suites
from icecream_rl.arena.multiplayer import (
    MultiplayerArena,
    format_multiplayer_standings,
    format_multiplayer_table,
    multiplayer_round_robin,
)
from icecream_rl.arena.ratings import Ratings
from icecream_rl.arena.report import format_leaderboard_table, format_payoff_matrix
from icecream_rl.arena.tournament import Tournament
from icecream_rl.experiments.pipeline import (
    TrainOptions,
    add_train_arguments,
    build_run,
    match_vs_anchor,
    policy_agents,
    run_from_args,
    train,
)
from icecream_rl.experiments.store import check_agent_fits, checkpoint_info, load_config


# --------------------------------------------------------------------- train


def handle_train(args: argparse.Namespace) -> None:
    run_from_args(args)


# -------------------------------------------------------------------- league


def handle_league(args: argparse.Namespace) -> None:
    from icecream_rl.experiments.pipeline import seed_everything
    from icecream_rl.league.population import PopulationLeague

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if cfg.get("seed") is not None:
        seed_everything(int(cfg["seed"]))
    league_block = dict(cfg.get("league") or {})
    if args.parallel:
        league_block["parallel"] = True
    for key in ("print_every", "checkpoint_every", "budget_per_learner"):
        value = getattr(args, key)
        if value is not None:
            league_block[key] = value
    cfg["league"] = league_block
    out = args.out or f"runs/{cfg.get('name', 'league')}"
    league = PopulationLeague(cfg, out_dir=out, resume=args.resume, device=args.device)
    print(
        f"League {cfg.get('name', 'league')!r}: {len(league.learners)} learners "
        f"({', '.join(f'{l.id}={l.algo}' for l in league.learners)}), anchors "
        f"{list(league.anchors)}, {league.rules.num_players}-player tables. Run directory: {out}",
        flush=True,
    )
    try:
        league.run(max_rounds=args.rounds, max_hours=args.max_hours)
    finally:
        league.close()


# ------------------------------------------------------------ eval/tournament


def _rules_from_args(args: argparse.Namespace) -> RuleConfig:
    """Rules from ``--rules-from`` (an experiment YAML) or else ``--suite``."""
    if args.rules_from:
        return RuleConfig(**((load_config(args.rules_from) or {}).get("rules") or {}))
    return get_benchmark_rules(args.suite)


def _unique_names(specs: list[str]) -> list[str]:
    """Agent specs as display names, suffixing repeats (heuristic, heuristic_2...)."""
    seen: dict[str, int] = {}
    out = []
    for s in specs:
        seen[s] = seen.get(s, 0) + 1
        out.append(s if seen[s] == 1 else f"{s}_{seen[s]}")
    return out


def _check_fits(agent: Agent, name: str, rules: RuleConfig) -> None:
    """Refuse an agent whose action space was built for another player count."""
    try:
        check_agent_fits(agent, rules)
    except ValueError as exc:
        print(f"Agent '{name}': {exc}. Pick a matching --suite or --rules-from.", file=sys.stderr)
        sys.exit(2)


def _build_agents(specs: list[str], rules: RuleConfig, temperature: float) -> dict[str, Agent]:
    names = _unique_names(specs)
    agents: dict[str, Agent] = {}
    for spec, name in zip(specs, names):
        kwargs: dict[str, Any] = {}
        if spec.startswith("ckpt:") and temperature is not None:
            kwargs["temperature"] = temperature
        agent = build_agent(spec, **kwargs)
        _check_fits(agent, name, rules)
        agents[name] = agent
    return agents


def handle_eval(args: argparse.Namespace) -> None:
    rules = _rules_from_args(args)
    p = rules.num_players
    if len(args.agents) != p:
        print(
            f"These rules are {p}-player, so eval needs exactly {p} agents "
            f"(got {len(args.agents)}).",
            file=sys.stderr,
        )
        sys.exit(1)
    agents = _build_agents(args.agents, rules, args.temperature)
    names = list(agents)

    if p == 2:
        arena = Arena(
            rules=rules, n_games=args.games, duplicate_deals=not args.no_duplicate,
            seed=args.seed,
        )
        name_a, name_b = names
        print(
            f"Evaluating {name_a} vs {name_b} on rules {rules.rule_hash()} "
            f"({args.games} deals, duplicate={arena.duplicate_deals})..."
        )
        res = arena.play(agents[name_a], agents[name_b], name_a=name_a, name_b=name_b)
        print("\n--- Match Results ---")
        print(f"Total Games Played: {res.n_games} ({res.n_deals} deals; wins and draws count deals)")
        print(f"{name_a} Wins: {res.a_wins} ({res.a_winrate * 100:.1f}%)")
        print(f"{name_b} Wins: {res.b_wins} ({(1.0 - res.a_winrate) * 100:.1f}%)")
        print(f"Draws: {res.draws}")
        print(f"Mean Score {name_a}: {res.a_mean_score:.2f}")
        print(f"Mean Score {name_b}: {res.b_mean_score:.2f}")
        return

    print(
        f"Evaluating {p} agents on rules {rules.rule_hash()} "
        f"({args.games} deals x {p} seat rotations)..."
    )
    res = MultiplayerArena(rules=rules, n_deals=args.games, seed=args.seed).play(
        [agents[n] for n in names], names
    )
    print()
    print(format_multiplayer_table(res))


def handle_league_report(args: argparse.Namespace) -> None:
    from icecream_rl.league.report import write_report

    if not os.path.exists(os.path.join(args.run_dir, "state.json")):
        print(f"{args.run_dir} is not a league run directory (no state.json).", file=sys.stderr)
        sys.exit(1)
    path = write_report(args.run_dir, out=args.out, recent_games=args.recent)
    print(f"Wrote {path}")


def handle_exploitability(args: argparse.Namespace) -> None:
    from icecream_rl.arena.exploitability import MICRO_RULES, nash_conv

    rules = (RuleConfig(**((load_config(args.rules_from) or {}).get("rules") or {}))
             if args.rules_from else MICRO_RULES)
    agents = _build_agents(args.agents, rules, args.temperature)
    print(f"Exact NashConv on rules {rules.rule_hash()} (score difference / 10; 0 = Nash):")
    for name, agent in agents.items():
        r = nash_conv(agent, rules, samples=args.samples, max_nodes=args.max_nodes)
        print(f"  {name:<32} nash_conv {r.nash_conv:.6f}   exploitability {r.exploitability:.6f}")
    print(f"({r.num_infosets} information states, {r.num_nodes:,} tree nodes)")


def handle_tournament(args: argparse.Namespace) -> None:
    rules = _rules_from_args(args)
    p = rules.num_players
    agents = _build_agents(args.agents, rules, args.temperature)
    print(f"Running {p}-player tournament with {len(agents)} agents: {list(agents)}...")

    if p == 2:
        arena = Arena(
            rules=rules, n_games=args.games, duplicate_deals=not args.no_duplicate,
            seed=args.seed,
        )
        res = Tournament(agents).round_robin(arena)
        board = Ratings(res).leaderboard()
        print("\n" + "=" * 40)
        print("           TOURNAMENT LEADERBOARD           ")
        print("=" * 40)
        print(format_leaderboard_table(board))
        print("\n" + "=" * 40)
        print("           PAYOFF MATRIX (WIN RATE)         ")
        print("=" * 40)
        print(format_payoff_matrix(res))
        return

    if len(agents) < p:
        print(f"A {p}-player tournament needs at least {p} agents.", file=sys.stderr)
        sys.exit(1)
    res = multiplayer_round_robin(agents, rules, n_deals=args.games, seed=args.seed)
    print(f"\n{len(res.tables)} tables, each {args.games} deals x {p} seat rotations\n")
    print(format_multiplayer_standings(res))


# --------------------------------------------------------------------- sweep


def _set_nested_key(d: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    curr = d
    for p in parts[:-1]:
        if p not in curr or not isinstance(curr[p], dict):
            curr[p] = {}
        curr = curr[p]
    curr[parts[-1]] = value


SWEEP_ALGO_DEFAULTS = {"num_envs": 8, "rollout_steps": 16, "epochs": 2}


def handle_sweep(args: argparse.Namespace) -> None:
    raw_cfg = load_config(args.config) or {}
    base_cfg = raw_cfg.get("base_config", raw_cfg)
    search_space = raw_cfg.get("search_space", {})
    rng = random.Random(args.seed)

    n_trials = args.trials
    steps_per_trial = (
        args.steps
        if args.steps is not None
        else (base_cfg.get("budget") or {}).get("total_steps", 2000)
    )

    print(f"Starting hyperparameter sweep: {n_trials} trials, {steps_per_trial} steps each")
    print(f"Search space parameters: {list(search_space.keys())}")

    results = []
    for trial_idx in range(n_trials):
        print(f"\n--- Running Trial {trial_idx + 1}/{n_trials} ---")
        trial_cfg = copy.deepcopy(base_cfg)
        sampled_params = {}
        for param_key, choices in search_space.items():
            val = rng.choice(choices)
            _set_nested_key(trial_cfg, param_key, val)
            sampled_params[param_key] = val
        print(f"Sampled parameters: {sampled_params}")

        setup = build_run(
            trial_cfg,
            max_steps=steps_per_trial,
            device=args.device,
            algo_defaults=SWEEP_ALGO_DEFAULTS,
        )
        train(
            setup,
            TrainOptions(
                out_dir=None,
                eval_every=0,
                progress=args.progress,
                handle_signals=False,
                label=f"Trial {trial_idx + 1}/{n_trials}",
            ),
        )

        # Score the trial's first policy against the heuristic anchor.
        agents, names = policy_agents(setup.trainer)
        winrate, mean_score = match_vs_anchor(
            agents[0], f"trial_{trial_idx}", "heuristic", setup.rules,
            games=args.eval_games, seed=42,
        )
        print(
            f"Trial {trial_idx + 1} Result: Win Rate vs Heuristic = {winrate * 100:.1f}%, "
            f"Mean Score = {mean_score:.2f}"
        )
        results.append(
            {
                "trial": trial_idx + 1,
                "winrate": winrate,
                "mean_score": mean_score,
                "params": sampled_params,
            }
        )

    results.sort(key=lambda x: x["winrate"], reverse=True)
    print("\n" + "=" * 50)
    print("           HYPERPARAMETER SWEEP LEADERBOARD           ")
    print("=" * 50)
    print("| Rank | Trial | Win Rate | Mean Score | Sampled Parameters |")
    print("|:---:|:---:|:---:|:---:|:---|")
    for rank, r in enumerate(results, start=1):
        params_str = ", ".join(f"{k.split('.')[-1]}={v}" for k, v in r["params"].items())
        print(
            f"| {rank} | Trial {r['trial']} | {r['winrate'] * 100:.1f}% | "
            f"{r['mean_score']:.2f} | {params_str} |"
        )


# ------------------------------------------------------------------- inspect


def handle_inspect(args: argparse.Namespace) -> None:
    info = checkpoint_info(args.checkpoint)
    m = info.manifest
    print(f"checkpoint:   {info.path}")
    print(f"algorithm:    {info.algo_name}")
    print(f"model class:  {info.model_name}")
    print(f"total steps:  {info.total_steps:,}")
    print(f"rules hash:   {info.rules_hash}")
    print(f"policies:     {info.num_policies}")
    tables = info.algo_name in ("cfr", "tabular_q")
    for i, cfg in enumerate(info.model_cfgs):
        sel = f"ckpt:{info.path}#seat{i}" if info.num_policies > 1 else f"ckpt:{info.path}"
        desc = (
            "(table policy)" if tables
            else cfg if cfg is not None else "(no config recorded; legacy rebuild)"
        )
        print(f"  [{i}] {desc}")
        print(f"      agent spec: {sel}")
    if m.get("hparams"):
        print(f"hparams:      {m['hparams']}")


# ----------------------------------------------------------------------- CLI


def _add_match_arguments(p: argparse.ArgumentParser, games_default: int) -> None:
    p.add_argument(
        "--suite", type=str, default="core4p", choices=list_benchmark_suites(),
        help="Benchmark ruleset (default: core4p)",
    )
    p.add_argument(
        "--rules-from", type=str, default=None, metavar="CONFIG",
        help="Use the rules block of this experiment YAML instead of --suite",
    )
    p.add_argument(
        "--games", type=int, default=games_default,
        help="Deals per matchup (each replayed with seats swapped/rotated)",
    )
    p.add_argument("--seed", type=int, default=42, help="Seed for the deals")
    p.add_argument(
        "--no-duplicate", action="store_true",
        help="2-player only: play each deal once instead of with seats swapped",
    )
    p.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature for checkpoint agents (0 = greedy; default: 1 for "
        "NFSP/CFR checkpoints, 0 otherwise)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ice Cream RL Experiment CLI")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    train_parser = subparsers.add_parser(
        "train", help="Train from an experiment YAML (checkpoints, logs, eval, resume)"
    )
    add_train_arguments(train_parser)

    eval_parser = subparsers.add_parser(
        "eval", help="Seat-balanced match between one agent per seat"
    )
    eval_parser.add_argument(
        "--agents", nargs="+", required=True, help="One agent spec per seat"
    )
    _add_match_arguments(eval_parser, games_default=50)

    tourney_parser = subparsers.add_parser(
        "tournament", help="Round-robin over a pool of agents"
    )
    tourney_parser.add_argument(
        "--agents", nargs="+", required=True, help="Agent specs in the pool"
    )
    _add_match_arguments(tourney_parser, games_default=30)

    sweep_parser = subparsers.add_parser("sweep", help="Random hyperparameter search")
    sweep_parser.add_argument("config", type=str, help="Path to sweep config YAML file")
    sweep_parser.add_argument("--trials", type=int, default=4, help="Number of trials")
    sweep_parser.add_argument("--steps", type=int, default=None, help="Steps per trial")
    sweep_parser.add_argument(
        "--eval-games", type=int, default=10,
        help="Deals in each trial's match against the heuristic",
    )
    sweep_parser.add_argument(
        "--seed", type=int, default=None, help="Seed for sampling the search space"
    )
    sweep_parser.add_argument("--device", type=str, default=None, help="Override algo.device")
    sweep_parser.add_argument(
        "--progress", choices=["auto", "bar", "log", "none"], default="auto",
        help="Progress display per trial",
    )

    inspect_parser = subparsers.add_parser(
        "inspect", help="Show what a checkpoint holds and how to load each policy"
    )
    inspect_parser.add_argument("checkpoint", type=str, help="Path to a .pt checkpoint")

    report_parser = subparsers.add_parser(
        "league-report", help="Write an HTML report (ratings, win matrix, replays) of a league run"
    )
    report_parser.add_argument("run_dir", type=str, help="The league's run directory")
    report_parser.add_argument("--out", type=str, default=None, help="Output file (default: <run_dir>/report.html)")
    report_parser.add_argument("--recent", type=int, default=2000,
                               help="Games in the win matrix's 'recent' view (default 2000)")

    expl_parser = subparsers.add_parser(
        "exploitability",
        help="Exact NashConv of agents on a tiny rule variant (needs open_spiel)",
    )
    expl_parser.add_argument("--agents", nargs="+", required=True, help="Agent specs to measure")
    expl_parser.add_argument(
        "--rules-from", type=str, default=None,
        help="Take the rules from this experiment YAML (default: 1 slot, 1 turn, matching on)",
    )
    expl_parser.add_argument("--samples", type=int, default=64,
                             help="Sampled actions per information state for black-box stochastic agents")
    expl_parser.add_argument("--max-nodes", type=int, default=2_000_000, dest="max_nodes",
                             help="Refuse game trees larger than this")
    expl_parser.add_argument("--temperature", type=float, default=None,
                             help="Sampling temperature for checkpoint agents")

    league_parser = subparsers.add_parser(
        "league", help="Train several learners against each other, with live ratings"
    )
    league_parser.add_argument("config", type=str, help="Path to a league config YAML")
    league_parser.add_argument("--out", type=str, default=None, help="Run directory (default: runs/<name>)")
    league_parser.add_argument("--resume", action="store_true", help="Continue from <run dir>/state.json")
    league_parser.add_argument("--rounds", type=int, default=None, help="Stop after this many more rounds")
    league_parser.add_argument("--max-hours", type=float, default=None, help="Wall-clock limit")
    league_parser.add_argument(
        "--budget-per-learner", type=int, default=None, dest="budget_per_learner",
        help="Decisions each learner makes before the league ends (overrides league.budget_per_learner)",
    )
    league_parser.add_argument("--print-every", type=int, default=None, dest="print_every",
                               help="Rounds between leaderboard printouts")
    league_parser.add_argument("--checkpoint-every", type=int, default=None, dest="checkpoint_every",
                               help="Rounds between checkpoints")
    league_parser.add_argument("--seed", type=int, default=None, help="Override the config seed")
    league_parser.add_argument("--device", type=str, default=None, help="Torch device for every learner")
    league_parser.add_argument("--parallel", action="store_true",
                               help="Run each learner in its own process (league.parallel)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    {
        "train": handle_train,
        "eval": handle_eval,
        "tournament": handle_tournament,
        "exploitability": handle_exploitability,
        "league-report": handle_league_report,
        "sweep": handle_sweep,
        "inspect": handle_inspect,
        "league": handle_league,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
