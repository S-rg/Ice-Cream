"""Experiment configs -> trainers, and the training loop (resume, signals, logs, snapshots, evaluation).

A config (YAML or dict)::

    name: ppo_connect4
    seed: 0
    game: connect_four                 # or {id: kuhn_poker, num_players: 3}, "pkg.mod:factory", "openspiel:..."
    max_steps: 2_000_000               # total environment steps (a resumed run continues to the same total)
    model:                             # see tabletop_rl.nn.actor_critic (omit for tabular/CFR methods)
      encoder: {type: cnn, channels: 64, res_blocks: 4}
    seat_models: [{...}, {...}]        # optional per-seat overrides (per-seat learners)
    algo: {name: ppo, lr: 3.0e-4, num_envs: 32}
    init_from: runs/bc/final.pt        # optional warm start (policy weights)
    opponents:                         # optional; default self-play
      type: league                     # selfplay | fixed | league
      agents: [random]                 # fixed: the pool; league: the anchors
      snapshot_every: 200000           # league options (tabletop_rl.opponents.LeagueConfig)
    eval:
      every: 100000                    # steps between evaluations (0: off)
      deals: 50
      against: [random, "mcts:simulations=50"]
      exploitability: false            # exact NashConv each evaluation (small games only)
    train:                             # loop options (TrainOptions); the CLI overrides these
      ckpt_every: 100000
      snapshot_every: 0
"""

from __future__ import annotations

import copy
import csv
import json
import os
import random
import signal
import sys
import time
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Optional

import numpy as np
import torch
import yaml

from tabletop_rl.algos.registry import build_trainer
from tabletop_rl.core.registry import game_factory, game_id
from tabletop_rl.experiments.store import load_config

# ------------------------------------------------------------------ building


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def build_opponents(block: Optional[dict[str, Any]]) -> Any:
    """An opponent provider from an ``opponents:`` block (``None``: self-play)."""
    from tabletop_rl.agents.registry import build_agent
    from tabletop_rl.opponents import FixedOpponents, LeagueConfig, SelfPlay, SnapshotLeague

    if not block:
        return None
    b = dict(block)
    kind = b.pop("type", "league" if "snapshot_every" in b else "fixed")
    agents = b.pop("agents", None)
    if kind == "selfplay":
        return SelfPlay()
    if kind == "fixed":
        if not agents:
            raise ValueError("opponents: type fixed needs agents: [...]")
        return FixedOpponents([build_agent(a) for a in agents], learner_seats=int(b.pop("learner_seats", 1)))
    if kind == "league":
        if agents is not None:
            b["anchors"] = agents
        return SnapshotLeague(LeagueConfig.from_dict(b))
    raise ValueError(f"Unknown opponents type {kind!r}; use selfplay, fixed or league")


def _policy_models(trainer: Any) -> list[Any]:
    if getattr(trainer, "models", None):
        return list(trainer.models)
    if getattr(trainer, "model", None) is not None:
        return [trainer.model]
    return []


def warm_start(trainer: Any, path: str) -> None:
    """Load policy weights from a checkpoint into the trainer's networks (``init_from:``)."""
    from tabletop_rl.experiments.store import parse_ckpt_spec, read_checkpoint, select_policy

    file, sel = parse_ckpt_spec(path)
    pols = [p for p in read_checkpoint(file)["policies"] if "state_dict" in p]
    models = _policy_models(trainer)
    if not models or not pols:
        raise ValueError(f"init_from: {path} has no network to load, or {trainer.algo_name} has none")
    if sel is not None or len(pols) == 1:
        src = [select_policy(pols, sel, file)] * len(models)
    elif len(pols) == len(models):
        src = pols
    else:
        raise ValueError(f"init_from: {file} has {len(pols)} networks, the trainer {len(models)}; pick one with #NAME")
    for m, p in zip(models, src):
        missing, unexpected = m.load_state_dict(p["state_dict"], strict=False)
        if unexpected or len(missing) == len(list(m.state_dict())):
            raise ValueError(f"init_from: {file} does not match the model architecture")
    print(f"Warm start: loaded {len(models)} network(s) from {file}" +
          (f" (missing in checkpoint: {len(missing)} tensors, left initialised)" if missing else ""), flush=True)


@dataclass
class RunSetup:
    name: str
    cfg: dict[str, Any]
    make_game: Callable[[], Any]
    trainer: Any
    max_steps: int
    provider: Any = None


def build_run(cfg: dict[str, Any] | str, device: str = "auto", seed: Optional[int] = None,
              max_steps: Optional[int] = None) -> RunSetup:
    """A trainer from an experiment config (see the module docstring)."""
    cfg = load_config(cfg) if isinstance(cfg, str) else copy.deepcopy(cfg)
    if seed is not None:
        cfg["seed"] = seed
    if max_steps is not None:
        cfg["max_steps"] = max_steps
    if "game" not in cfg:
        raise ValueError("The config needs a game: block")
    if "algo" not in cfg:
        raise ValueError("The config needs an algo: block")
    s = cfg.get("seed")
    if s is not None:
        seed_everything(int(s))
    make_game = game_factory(cfg["game"])
    algo = {"name": cfg["algo"]} if isinstance(cfg["algo"], str) else dict(cfg["algo"])
    kw: dict[str, Any] = {"seed": s, "device": device, "max_total_steps": int(cfg.get("max_steps", 100_000)),
                          "game_id": game_id(cfg["game"])}
    if cfg.get("model"):
        kw["model"] = cfg["model"]
    if cfg.get("seat_models"):
        kw["seat_model_cfgs"] = cfg["seat_models"]
    trainer = build_trainer(algo, make_game, **kw)
    trainer.game_config = cfg["game"] if not callable(cfg["game"]) else None
    provider = build_opponents(cfg.get("opponents"))
    if provider is not None:
        if not getattr(trainer, "plays_to_learn", True):
            print(f"NOTE: {trainer.algo_name} learns from its own traversals, not from games; ignoring opponents:",
                  file=sys.stderr)
            provider = None
        else:
            trainer.set_opponents(provider)
    if cfg.get("init_from"):
        warm_start(trainer, cfg["init_from"])
    return RunSetup(cfg.get("name", algo["name"]), cfg, make_game, trainer, int(cfg.get("max_steps", 100_000)),
                    provider)


# ------------------------------------------------------------------ logging


class CsvLog:
    """Append-only CSV. The header is fixed by the first row (or the existing file on resume)."""

    def __init__(self, path: str, first_fields: list[str]) -> None:
        self.path = path
        exists = os.path.exists(path) and os.path.getsize(path) > 0
        self.fields: Optional[list[str]] = None
        if exists:
            with open(path, newline="", encoding="utf-8") as f:
                self.fields = next(csv.reader(f), None)
        self.first_fields = first_fields
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w: Optional[csv.DictWriter] = None
        if self.fields:
            self.w = csv.DictWriter(self.f, fieldnames=self.fields, extrasaction="ignore")

    def write(self, row: dict[str, Any]) -> None:
        if self.w is None:
            self.fields = self.first_fields + sorted(k for k in row if k not in self.first_fields)
            self.w = csv.DictWriter(self.f, fieldnames=self.fields, extrasaction="ignore")
            self.w.writeheader()
        self.w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
        self.f.flush()

    def close(self) -> None:
        self.f.close()


@dataclass
class StopFlag:
    requested: bool = False
    signame: str = ""


def install_signal_handlers(flag: StopFlag) -> dict[int, Any]:
    """Make SIGINT/SIGTERM request a clean stop (checkpoint, then exit). Returns the previous handlers."""

    def handler(signum, _frame):
        if flag.requested:
            print("\nSecond signal received, exiting immediately.", flush=True)
            sys.exit(130)
        flag.requested = True
        flag.signame = signal.Signals(signum).name
        print(f"\n{flag.signame} received. Finishing the current update, writing a checkpoint, then stopping. "
              "Signal again to exit now.", flush=True)

    previous: dict[int, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous[sig] = signal.signal(sig, handler)
        except (ValueError, OSError):
            pass  # not on the main thread
    return previous


def _restore_signal_handlers(previous: dict[int, Any]) -> None:
    for sig, h in previous.items():
        try:
            signal.signal(sig, h)
        except (ValueError, OSError, TypeError):
            pass


# ------------------------------------------------------------------ evaluation


def evaluate_trainer(trainer: Any, make_game: Callable[[], Any], against: list[Any], deals: int = 50,
                     seed: int = 98765, exploit: bool = False) -> dict[str, float]:
    """Each of the trainer's policies against each opponent spec (every other seat), plus exploitability."""
    from tabletop_rl.agents.registry import build_agent
    from tabletop_rl.arena import evaluate

    n = trainer.num_players
    row: dict[str, float] = {}
    agents = trainer.eval_agents()
    names = [p["name"] for p in trainer.policies()]
    for spec in against:
        opp_name = spec if isinstance(spec, str) else spec.get("name", "opponent")
        for name, agent in zip(names, agents):
            opps = [build_agent(spec) for _ in range(n - 1)]
            r = evaluate(make_game, [agent] + opps, deals=deals, seed=seed)
            row[f"{name}_vs_{opp_name}_win"] = float(r.win_rate[0])
            row[f"{name}_vs_{opp_name}_return"] = float(r.mean_return[0])
    if exploit:
        from tabletop_rl.arena.exploitability import exploitability

        pol = agents if len(agents) == n else agents[0]
        res = exploitability(make_game, list(pol) if isinstance(pol, list) else pol)
        row["nash_conv"] = res.nash_conv
        row["exploitability"] = res.exploitability
    return row


# ------------------------------------------------------------------ training loop


@dataclass
class TrainOptions:
    """How :func:`train` runs. Intervals are in environment steps; 0 disables one.

    With ``out_dir`` unset the loop only trains (no files, no resume).
    """

    out_dir: Optional[str] = None
    resume: bool = False
    ckpt_every: int = 100_000
    snapshot_every: int = 0
    eval_every: int = 0
    eval_deals: int = 50
    eval_against: list[Any] = field(default_factory=lambda: ["random"])
    eval_exploitability: bool = False
    eval_seed: int = 98765
    max_hours: Optional[float] = None
    log_every: int = 1
    print_every: int = 20
    progress: str = "auto"  # bar, log, none, auto
    final_output: Optional[str] = None
    handle_signals: bool = True
    label: str = ""

    @classmethod
    def from_config(cls, cfg: dict[str, Any], **overrides: Any) -> "TrainOptions":
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in (cfg.get("train") or {}).items() if k in known}
        ev = cfg.get("eval") or {}
        for src, dst in (("every", "eval_every"), ("deals", "eval_deals"), ("against", "eval_against"),
                         ("exploitability", "eval_exploitability"), ("seed", "eval_seed")):
            if src in ev:
                kw[dst] = ev[src]
        kw.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(cfg.get("train") or {}) - known
        if unknown:
            raise ValueError(f"Unknown train options: {sorted(unknown)}")
        return cls(**kw)


@dataclass
class TrainResult:
    total_steps: int
    updates: int
    elapsed_s: float
    stop_reason: str
    last_metrics: dict[str, Any] = field(default_factory=dict)
    last_eval: dict[str, Any] = field(default_factory=dict)
    final_checkpoint: Optional[str] = None


def _write_config_snapshot(setup: RunSetup, opts: TrainOptions, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({**{k: v for k, v in setup.cfg.items() if not callable(v)},
                        "options": {k: v for k, v in vars(opts).items() if k != "handle_signals"},
                        "spec_hash": setup.trainer.spec.spec_hash()}, f, sort_keys=False)


def _reload_league_snapshots(setup: RunSetup, out: str) -> None:
    import glob
    import re

    from tabletop_rl.experiments.store import load_agents

    league = setup.provider
    found = []
    for path in glob.glob(os.path.join(out, "league", "snap_step*.pt")):
        m = re.search(r"snap_step(\d+)\.pt$", path)
        if m:
            found.append((int(m.group(1)), path))
    temp = league.config.temperature
    if temp is None:
        temp = setup.trainer.eval_temperature
    for step, path in sorted(found)[-league.config.max_snapshots:]:
        league.add_snapshot(f"step{step}", load_agents(path, temperature=temp))
    if found:
        print(f"League: reloaded {len(league.snapshot_names)} snapshots.", flush=True)


def train(setup: RunSetup, opts: TrainOptions) -> TrainResult:
    """Train up to ``setup.max_steps`` total environment steps (a resumed run continues to the same total)."""
    from tabletop_rl.opponents import SnapshotLeague

    trainer = setup.trainer
    out = opts.out_dir
    latest = os.path.join(out, "ckpt_latest.pt") if out else None
    league = setup.provider if isinstance(setup.provider, SnapshotLeague) else None
    if opts.resume and not out:
        raise ValueError("resume needs a run directory (out_dir)")
    if out:
        os.makedirs(out, exist_ok=True)
        if opts.resume:
            if os.path.exists(latest):
                trainer.load_checkpoint(latest)
                print(f"Resumed from {latest} at {trainer.total_steps:,} steps.", flush=True)
                if league is not None:
                    _reload_league_snapshots(setup, out)
            else:
                print(f"--resume given but {latest} does not exist; starting fresh.", flush=True)
        _write_config_snapshot(setup, opts, os.path.join(out, "config_used.yaml"))

    metrics_log = eval_log = None
    if out:
        metrics_log = CsvLog(os.path.join(out, "metrics.csv"), ["step", "update", "elapsed_s"])
        eval_log = CsvLog(os.path.join(out, "eval.csv"), ["step", "elapsed_s"])

    progress = opts.progress
    if progress == "auto":
        progress = "bar" if sys.stdout.isatty() else "log"
    bar = None
    emit: Callable[[str], None] = lambda s: print(s, flush=True)  # noqa: E731
    if progress == "bar":
        from tqdm import tqdm

        bar = tqdm(total=setup.max_steps, initial=min(int(trainer.total_steps), setup.max_steps),
                   desc=opts.label or f"Training {setup.name}", unit="steps", leave=bool(out))
        emit = tqdm.write

    flag = StopFlag()
    previous = install_signal_handlers(flag) if opts.handle_signals else {}

    def next_at(every: int) -> Optional[int]:
        return trainer.total_steps + every if every and every > 0 else None

    start_wall, start_steps = time.time(), int(trainer.total_steps)
    next_ckpt = next_at(opts.ckpt_every) if out else None
    next_snap = next_at(opts.snapshot_every) if out else None
    next_eval = next_at(opts.eval_every)
    next_league = next_at(league.config.snapshot_every) if league is not None else None
    deadline = start_wall + opts.max_hours * 3600 if opts.max_hours else None
    update, metrics, last_eval = 0, {}, {}
    stop_reason, final_ckpt = "budget reached", None

    def run_eval(step: int, elapsed: float) -> None:
        nonlocal last_eval
        row = evaluate_trainer(trainer, setup.make_game, list(opts.eval_against), opts.eval_deals, opts.eval_seed,
                               opts.eval_exploitability)
        last_eval = row
        if eval_log is not None:
            eval_log.write({"step": step, "elapsed_s": round(elapsed, 1), **row})
        emit(f"eval @ {step:,}: " + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if not k.endswith("_return")))

    try:
        while trainer.total_steps < setup.max_steps:
            before = int(trainer.total_steps)
            metrics = trainer.train_step()
            update += 1
            elapsed = time.time() - start_wall
            step = int(trainer.total_steps)
            if step <= before:
                stop_reason = "trainer made no progress"
                break
            if bar is not None:
                bar.update(max(0, min(step, setup.max_steps) - bar.n))
                shown = {k: f"{v:.3g}" for k, v in metrics.items() if k in ("loss", "policy_loss", "entropy",
                                                                            "iteration", "p0_return")}
                bar.set_postfix(shown)
            if metrics_log is not None and update % max(1, opts.log_every) == 0:
                row = {"step": step, "update": update, "elapsed_s": round(elapsed, 1), **metrics}
                if league is not None:
                    row["league_size"] = league.size()
                metrics_log.write(row)
            if progress == "log" and opts.print_every and update % opts.print_every == 0:
                sps = (step - start_steps) / max(1e-9, elapsed)
                eta = max(0, setup.max_steps - step) / sps if sps > 0 else float("nan")
                shown = "  ".join(f"{k} {v:+.4f}" for k, v in metrics.items()
                                  if k.endswith("loss") or k.endswith("_return") or k == "exploitability")
                emit(f"[{step:>12,}/{setup.max_steps:,}] {sps:8.0f} steps/s  {shown}  eta {eta / 3600:5.2f}h")
            if next_eval is not None and step >= next_eval:
                next_eval = step + opts.eval_every
                run_eval(step, elapsed)
            if next_ckpt is not None and step >= next_ckpt:
                next_ckpt = step + opts.ckpt_every
                trainer.save_checkpoint(latest)
            if next_league is not None and step >= next_league:
                next_league = step + league.config.snapshot_every
                league.add_snapshot(f"step{step}", trainer.snapshot_agents(league.config.temperature))
                if out:
                    trainer.save_checkpoint(os.path.join(out, "league", f"snap_step{step}.pt"))
                emit(f"league: added snapshot step{step} ({league.size()} frozen policies)")
            if next_snap is not None and step >= next_snap:
                next_snap = step + opts.snapshot_every
                snap = os.path.join(out, f"ckpt_step{step}.pt")
                trainer.save_checkpoint(snap)
                emit(f"snapshot written: {snap}")
            if flag.requested:
                stop_reason = f"interrupted by {flag.signame}"
                break
            if deadline is not None and time.time() >= deadline:
                stop_reason = f"wall-clock limit of {opts.max_hours}h reached"
                break
        if stop_reason == "budget reached":
            if opts.eval_every:
                run_eval(int(trainer.total_steps), time.time() - start_wall)
            if out:
                final_ckpt = os.path.join(out, "final.pt")
                trainer.save_checkpoint(final_ckpt)
            if opts.final_output:
                trainer.save_checkpoint(opts.final_output)
                final_ckpt = opts.final_output
    except BaseException as exc:
        stop_reason = f"error: {exc!r}"
        raise
    finally:
        if bar is not None:
            bar.close()
        _restore_signal_handlers(previous)
        if out:
            # A checkpoint on the way out is the difference between a resumable run and a lost one.
            try:
                trainer.save_checkpoint(latest)
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED to write checkpoint {latest}: {exc!r}", file=sys.stderr)
            with open(os.path.join(out, "state.json"), "w", encoding="utf-8") as f:
                json.dump({"name": setup.name, "algo": trainer.algo_name, "total_steps": int(trainer.total_steps),
                           "max_steps": setup.max_steps, "updates_this_session": update,
                           "elapsed_s": round(time.time() - start_wall, 1), "stop_reason": stop_reason,
                           "spec_hash": trainer.spec.spec_hash()}, f, indent=2)
        for log in (metrics_log, eval_log):
            if log is not None:
                log.close()
        trainer.close()  # worker processes (AlphaZero num_workers)
    return TrainResult(int(trainer.total_steps), update, round(time.time() - start_wall, 1), stop_reason, metrics,
                       last_eval, final_ckpt)


def run_experiment(cfg: dict[str, Any] | str, out_dir: Optional[str] = None, device: str = "auto",
                   **options: Any) -> TrainResult:
    """Build and train from a config in one call (the Python equivalent of ``tabletop-rl train``)."""
    cfg = load_config(cfg) if isinstance(cfg, str) else cfg
    setup = build_run(cfg, device=device)
    return train(setup, TrainOptions.from_config(cfg, out_dir=out_dir, **options))
