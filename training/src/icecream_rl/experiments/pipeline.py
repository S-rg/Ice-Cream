"""Shared training pipeline: experiment config -> models -> trainer -> training loop.

Every training entry point goes through this module (``run train``,
``run sweep`` and the ``longrun`` alias), so a config builds the same models
and trainer no matter which command runs it, and every run gets the same
checkpointing, logging and evaluation.

The pieces, in the order a run uses them:

* :func:`build_run` turns an experiment config into a :class:`RunSetup`: the
  ruleset, one model config per policy (forced to match the ruleset's action
  space where the model has one), the models and the trainer.
* :func:`train` drives ``trainer.train_step()`` up to a step budget. With a run
  directory it also writes checkpoints, numbered snapshots, ``metrics.csv``,
  ``eval.csv`` and ``action_mix.csv``, and can resume. Without one it only
  trains, which is what the sweep uses.
* :func:`evaluate` measures the current policies against each other (when there
  is more than one) and against the fixed heuristic and random anchors, with
  fixed seeds so successive evaluations are comparable.

:func:`add_train_arguments` and :func:`run_from_args` expose all of this as one
set of command-line options.
"""

from __future__ import annotations

import argparse
import copy
import csv
import glob
import inspect
import re
import json
import os
import random
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch
import yaml

from icecream import ActionLayout, RuleConfig
from icecream_rl.agents.neural import NeuralAgent
from icecream_rl.agents.registry import build_agent
from icecream_rl.algos.registry import TRAINER_REGISTRY, build_trainer
from icecream_rl.arena.arena import Arena
from icecream_rl.arena.multiplayer import MultiplayerArena, format_multiplayer_table
from icecream_rl.experiments.store import load_config
from icecream_rl.models.registry import MODEL_REGISTRY, build_model

ANCHORS = ("heuristic", "random")

# Past selves each evaluation plays against: the newest kept snapshot, and the
# kept snapshot nearest half the current step count.
PAST_REFS = ("prev", "half")

# Action families, in ActionLayout block order. Used for behavioural logging.
ACTION_FAMILIES = (
    "draw",
    "stop",
    "discard",
    "replace",
    "peek_own",
    "peek_other",
    "swap_pair",
    "q_decide",
    "pass",
    "match",
)


# --------------------------------------------------------------------- setup


def _ctor_params(fn: Any) -> tuple[set[str], bool]:
    """Parameter names a callable accepts, and whether it takes ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return set(), True
    names = set(sig.parameters)
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    return names, var_kw


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch so a run's initialization is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_algo_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the ``algo`` block as a dict with a ``name`` (default ``ppo``)."""
    algo = cfg.get("algo") or {"name": "ppo"}
    if isinstance(algo, str):
        algo = {"name": algo}
    algo = dict(algo)
    algo.setdefault("name", "ppo")
    return algo


def is_per_seat(algo_cfg: dict[str, Any], factory: Any = None) -> bool:
    """True when the algorithm trains one independent policy per seat.

    That is any trainer with a ``shared_policy`` option set (or defaulting) to
    false: MAPPO with ``shared_policy: false``, and DQN, NFSP and DMC unless
    ``shared_policy: true``.
    """
    if factory is None:
        factory = _trainer_factory(algo_cfg.get("name", "ppo"))
    try:
        param = inspect.signature(factory).parameters.get("shared_policy")
    except (TypeError, ValueError):
        param = None
    if param is None:
        return False
    default = True if param.default is inspect.Parameter.empty else bool(param.default)
    return not bool(algo_cfg.get("shared_policy", default))


def resolve_model_cfg(model_cfg: dict[str, Any], rules: RuleConfig) -> dict[str, Any]:
    """Make a model config's action space match the ruleset.

    Flat-layout models (``flat_mlp``, ``gru_flat``, ``lstm_flat``, ``composed``)
    size their policy head from ``num_players`` and ``max_slots``. The flat
    action space grows with the opponent count (78 actions at 4 players vs 38
    at 2), so a model left at the default of 2 players would build a head of
    the wrong width. For those models both values are set from the rules.

    Token models (``deepsets_gru``, ``relational_gnn``, ``slot_transformer_gru``)
    take ``max_players``/``max_slots`` as capacity limits instead, and are left
    exactly as configured.
    """
    cfg = dict(model_cfg or {})
    ctor = MODEL_REGISTRY.get(cfg.get("name", ""))
    if ctor is None:
        return cfg
    params, _ = _ctor_params(ctor)
    if "num_players" in params:
        cfg["num_players"] = rules.num_players
        if "max_slots" in params:
            cfg["max_slots"] = rules.max_slots
    return cfg


def seat_model_cfgs(
    cfg: dict[str, Any], rules: RuleConfig, algo_cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """One resolved model config per policy the trainer will hold.

    A per-seat algorithm (MAPPO with ``shared_policy: false``) gets one config
    per seat, each with the matching ``seat_models`` entry merged over the
    ``model`` block, so each seat is built (and randomly initialized) on its
    own. Everything else gets a single config.
    """
    base = dict(cfg.get("model") or {})
    overrides = cfg.get("seat_models") or []
    if not is_per_seat(algo_cfg):
        if overrides:
            print(
                "NOTE: seat_models is only used by per-seat training (mappo with "
                "shared_policy: false, or dqn/nfsp/dmc); ignoring it.",
                file=sys.stderr,
            )
        return [resolve_model_cfg(base, rules)]

    out = []
    for p in range(rules.num_players):
        seat = dict(base)
        if overrides:
            o = overrides[p % len(overrides)]
            if isinstance(o, dict):
                seat.update(o)
        out.append(resolve_model_cfg(seat, rules))
    return out


def _trainer_factory(name: str) -> Any:
    import icecream_rl.algos  # noqa: F401  (registers every trainer)

    key = name.lower()
    if key not in TRAINER_REGISTRY:
        raise KeyError(
            f"Trainer '{name}' not found. Available trainers: {sorted(TRAINER_REGISTRY)}"
        )
    return TRAINER_REGISTRY[key]


def warm_start(models: list[Any], spec: Any) -> None:
    """Load initial weights into ``models`` from a checkpoint (``init_from:``).

    ``spec`` is a checkpoint path, optionally with ``#seatN``. With a per-seat
    checkpoint and no seat selector, model k gets seat k's weights (wrapping);
    otherwise every model gets the selected policy.
    """
    from icecream_rl.experiments.store import load_policy_states, parse_ckpt_spec

    path, seat = parse_ckpt_spec(str(spec))
    states = load_policy_states(path)
    for k, m in enumerate(models):
        idx = seat if seat is not None else k % len(states)
        if idx >= len(states):
            raise ValueError(f"init_from: {path} has no seat {idx}")
        try:
            m.load_state_dict(states[idx])
        except RuntimeError as exc:
            raise ValueError(
                f"init_from: weights from {path} (seat {idx}) do not fit model {k}; "
                "the architecture and rules must match the checkpoint's. "
                f"Details: {exc}"
            ) from exc


@dataclass
class RunSetup:
    """Everything built from an experiment config, ready to train."""

    name: str
    cfg: dict[str, Any]
    rules: RuleConfig
    algo_cfg: dict[str, Any]
    model_cfgs: list[dict[str, Any]]
    trainer: Any
    max_steps: int


def build_run(
    cfg: dict[str, Any],
    max_steps: Optional[int] = None,
    device: Optional[str] = None,
    algo_defaults: Optional[dict[str, Any]] = None,
) -> RunSetup:
    """Build the ruleset, models and trainer an experiment config describes.

    ``max_steps`` defaults to ``budget.total_steps`` (10,000 if absent).
    ``algo_defaults`` fill in algorithm settings the config leaves unset.
    ``device`` overrides ``algo.device``.
    """
    name = cfg.get("name", "run")
    rules = RuleConfig(**(cfg.get("rules") or {}))
    algo_cfg = normalize_algo_cfg(cfg)
    for k, v in (algo_defaults or {}).items():
        algo_cfg.setdefault(k, v)
    if device:
        algo_cfg["device"] = device
    if max_steps is None:
        max_steps = int((cfg.get("budget") or {}).get("total_steps", 10_000))

    if cfg.get("seed") is not None:
        seed_everything(int(cfg["seed"]))

    factory = _trainer_factory(algo_cfg["name"])
    if getattr(factory, "uses_model", True):
        model_cfgs = seat_model_cfgs(cfg, rules, algo_cfg)
        models = [build_model(c) for c in model_cfgs]
        if cfg.get("init_from"):
            warm_start(models, cfg["init_from"])
        model_arg: Any = models if len(models) > 1 else models[0]
    else:
        # Tabular methods (cfr, tabular_q) keep tables, not networks.
        model_cfgs, model_arg = [], None

    # Only pass the extras a trainer actually takes.
    params, var_kw = _ctor_params(factory)
    extras: dict[str, Any] = {
        "max_total_steps": max_steps,
        "model_cfg": model_cfgs[0] if model_cfgs else None,
        "seat_model_cfgs": model_cfgs if len(model_cfgs) > 1 else None,
        "seed": cfg.get("seed"),
    }
    kwargs = {
        k: v
        for k, v in extras.items()
        if v is not None and k not in algo_cfg and (k in params or var_kw)
    }
    trainer = build_trainer(algo_cfg, model=model_arg, rules=rules, **kwargs)
    return RunSetup(
        name=name,
        cfg=cfg,
        rules=rules,
        algo_cfg=algo_cfg,
        model_cfgs=model_cfgs,
        trainer=trainer,
        max_steps=int(max_steps),
    )


# ---------------------------------------------------------------- evaluation


def policy_models(trainer: Any) -> list[Any]:
    """The trainer's live policy networks: one per seat, or the single model."""
    if getattr(trainer, "shared_policy", True) is False and hasattr(trainer, "models"):
        return list(trainer.models)
    model = getattr(trainer, "model", None)
    return [model] if model is not None else []


def policy_agents(
    trainer: Any, temperature: Optional[float] = None
) -> tuple[list[Any], list[str]]:
    """Wrap each live policy as an evaluation agent, with display names.

    Trainers without networks (CFR, tabular Q) provide ``eval_agents()``.
    ``temperature`` defaults to the trainer's ``eval_temperature`` (0, greedy,
    for most; 1 for NFSP, whose average policy is stochastic).

    The trainer's own device is passed through deliberately: ``NeuralAgent``
    calls ``model.to(device)`` on construction, so the default of "cpu" would
    move the live networks off the accelerator in the middle of a run,
    stranding them away from their optimizer state.
    """
    if hasattr(trainer, "eval_agents"):
        return trainer.eval_agents()
    if temperature is None:
        temperature = float(getattr(trainer, "eval_temperature", 0.0))
    models = policy_models(trainer)
    device = str(getattr(trainer, "device", "cpu"))
    agents = [NeuralAgent(model=m, temperature=temperature, device=device) for m in models]
    names = [f"seat{p}" for p in range(len(models))] if len(models) > 1 else ["policy"]
    return agents, names


def match_vs_anchor(
    agent: Any,
    name: str,
    anchor: str,
    rules: RuleConfig,
    games: int,
    seed: int,
) -> tuple[float, float]:
    """Win rate and mean score of ``agent`` against a fixed anchor bot.

    Two players: a duplicate-deal :class:`Arena` match. More players: the
    anchor fills every other seat of a seat-rotated :class:`MultiplayerArena`,
    since a policy is built for one specific action space and cannot be
    dropped into a smaller game.
    """
    p = rules.num_players
    return match_vs_opponents(
        agent, name, [build_agent(anchor) for _ in range(p - 1)], anchor, rules, games, seed
    )


def match_vs_opponents(
    agent: Any,
    name: str,
    opponents: list[Any],
    opponent_name: str,
    rules: RuleConfig,
    games: int,
    seed: int,
) -> tuple[float, float]:
    """Win rate and mean score of ``agent`` with ``opponents`` in every other seat."""
    p = rules.num_players
    if len(opponents) != p - 1:
        raise ValueError(f"Expected {p - 1} opponents, got {len(opponents)}")
    if p == 2:
        res = Arena(rules=rules, n_games=games, seed=seed).play(
            agent, opponents[0], name_a=name, name_b=opponent_name
        )
        return res.a_winrate, res.a_mean_score
    names = [name] + [f"{opponent_name}_{k}" for k in range(p - 1)]
    r = MultiplayerArena(rules=rules, n_deals=max(1, games // p), seed=seed + 7).play(
        [agent] + list(opponents), names
    )
    return r.winrate(name), r.mean_score[name]


def kept_snapshots(out_dir: str) -> list[tuple[int, str]]:
    """The run directory's ``ckpt_step<N>.pt`` files as (step, path), oldest first."""
    found = []
    for path in glob.glob(os.path.join(out_dir, "ckpt_step*.pt")):
        m = re.search(r"ckpt_step(\d+)\.pt$", path)
        if m:
            found.append((int(m.group(1)), path))
    return sorted(found)


def pick_past_snapshots(
    snapshots: list[tuple[int, str]], step: int
) -> dict[str, tuple[int, str]]:
    """Choose the snapshots an evaluation at ``step`` plays against.

    ``prev`` is the newest snapshot older than ``step``; ``half`` is the one
    nearest ``step / 2``. Beating ``prev`` but not ``half`` is what cycling
    looks like. Empty until a snapshot older than ``step`` exists; with a single
    snapshot both names point at it.
    """
    older = [s for s in snapshots if s[0] < step]
    if not older:
        return {}
    half = min(older, key=lambda s: (abs(s[0] - step / 2), s[0]))
    return {"prev": older[-1], "half": half}


def match_vs_past(
    agent: Any,
    name: str,
    snapshot: str,
    rules: RuleConfig,
    games: int,
    seed: int,
    device: str = "cpu",
) -> tuple[float, float]:
    """Win rate and mean score of ``agent`` against its own policy from ``snapshot``.

    The past policy fills every other seat, as the anchors do. A per-seat
    policy (``seat<N>``) faces the same seat's past policy.
    """
    m = re.fullmatch(r"seat(\d+)", name)
    spec = f"ckpt:{snapshot}#seat{m.group(1)}" if m else f"ckpt:{snapshot}"
    past = build_agent(spec, device=device)
    # One loaded agent in several seats: the arena gives each seat its own copy.
    return match_vs_opponents(
        agent, name, [past] * (rules.num_players - 1), "past", rules, games, seed
    )


def eval_fieldnames(names: list[str]) -> list[str]:
    fields = ["step", "elapsed_s"]
    if len(names) > 1:
        for n in names:
            fields += [f"{n}_winrate", f"{n}_score"]
    for n in names:
        for anchor in ANCHORS:
            fields += [f"{n}_vs_{anchor}_winrate", f"{n}_vs_{anchor}_score"]
    for ref in PAST_REFS:
        fields.append(f"{ref}_step")
        for n in names:
            fields += [f"{n}_vs_{ref}_winrate", f"{n}_vs_{ref}_score"]
    return fields


def evaluate(
    trainer: Any,
    rules: RuleConfig,
    eval_deals: int,
    anchor_games: int,
    eval_seed: int,
    past: Optional[dict[str, tuple[int, str]]] = None,
) -> dict[str, Any]:
    """Run the evaluation suite and return a flat row of results.

    ``past`` maps a reference name (see :data:`PAST_REFS`) to the (step, path)
    of an earlier snapshot of this run; each policy then also plays its own
    past self from that snapshot, at ``anchor_games`` games.

    The ``_table`` key holds a printable head-to-head table (empty when there is
    only one policy). Fixed seeds make successive evaluations comparable rather
    than differing by deal luck. Each model's train/eval mode is restored
    afterwards.
    """
    models = policy_models(trainer)
    modes = [m.training for m in models]
    try:
        agents, names = policy_agents(trainer)
        row: dict[str, Any] = {"_table": ""}

        if len(agents) > 1 and len(agents) == rules.num_players:
            h2h = MultiplayerArena(rules=rules, n_deals=eval_deals, seed=eval_seed).play(
                agents, names
            )
            for n in names:
                row[f"{n}_winrate"] = h2h.winrate(n)
                row[f"{n}_score"] = h2h.mean_score[n]
            row["_table"] = format_multiplayer_table(h2h)

        for agent, n in zip(agents, names):
            for anchor in ANCHORS:
                try:
                    wr, sc = match_vs_anchor(agent, n, anchor, rules, anchor_games, eval_seed)
                    row[f"{n}_vs_{anchor}_winrate"] = wr
                    row[f"{n}_vs_{anchor}_score"] = sc
                except Exception as exc:
                    # Anchors are diagnostics; a failure here must not end a run.
                    row[f"{n}_vs_{anchor}_error"] = repr(exc)

        device = str(getattr(trainer, "device", "cpu"))
        played: dict[tuple[str, str], tuple[float, float]] = {}
        for ref, (snap_step, path) in (past or {}).items():
            row[f"{ref}_step"] = snap_step
            for agent, n in zip(agents, names):
                try:
                    # prev and half are the same file early in a run.
                    if (n, path) not in played:
                        played[(n, path)] = match_vs_past(
                            agent, n, path, rules, anchor_games, eval_seed, device
                        )
                    wr, sc = played[(n, path)]
                    row[f"{n}_vs_{ref}_winrate"] = wr
                    row[f"{n}_vs_{ref}_score"] = sc
                except Exception as exc:
                    row[f"{n}_vs_{ref}_error"] = repr(exc)
        return row
    finally:
        for m, was_training in zip(models, modes):
            m.train(was_training)


# ------------------------------------------------------------------- logging


def action_family(layout: ActionLayout, action: int) -> str:
    """Map a flat action index to its family name."""
    s, n = layout.max_slots, layout.num_players
    if action == layout.draw_off:
        return "draw"
    if action == layout.stop_off:
        return "stop"
    if action == layout.discard_off:
        return "discard"
    if layout.replace_off <= action < layout.replace_off + s:
        return "replace"
    if layout.peek_own_off <= action < layout.peek_own_off + s:
        return "peek_own"
    if layout.peek_other_off <= action < layout.peek_other_off + (n - 1) * s:
        return "peek_other"
    if layout.swap_pair_off <= action < layout.swap_pair_off + s * (n - 1) * s:
        return "swap_pair"
    if layout.q_decide_off <= action < layout.q_decide_off + 2:
        return "q_decide"
    if action == layout.pass_off:
        return "pass"
    if layout.match_off <= action < layout.match_off + s:
        return "match"
    return "unknown"


class CsvLog:
    """Append-only CSV with a header written once and a flush after every row.

    Flushing per row costs little next to an update and means a killed process
    still leaves a readable log.
    """

    def __init__(self, path: str, fieldnames: list[str]) -> None:
        self.path = path
        is_new = not os.path.exists(path) or os.path.getsize(path) == 0
        if not is_new:
            # Appending to an existing log (a resumed run): keep its columns so
            # new rows line up with the header already in the file.
            with open(path, newline="", encoding="utf-8") as fh:
                header = next(csv.reader(fh), None)
            if header:
                fieldnames = header
        self.fieldnames = fieldnames
        self._fh = open(path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=fieldnames, extrasaction="ignore")
        if is_new:
            self._writer.writeheader()
            self._fh.flush()

    def write(self, row: dict[str, Any]) -> None:
        self._writer.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


def trainer_actions(trainer: Any) -> list[list[int]]:
    """Actions each learner seat took in the latest rollout (empty if unknown)."""
    if hasattr(trainer, "recent_actions"):
        return [list(a) for a in trainer.recent_actions]
    if hasattr(trainer, "buffers"):
        return [[int(tr.action) for tr in b.transitions] for b in trainer.buffers]
    if hasattr(trainer, "buffer"):
        return [[int(tr.action) for tr in trainer.buffer.transitions]]
    return []


def log_action_mix(
    trainer: Any, layout: ActionLayout, step: int, log: CsvLog, elapsed: float
) -> None:
    """Record each learner's action-family distribution from the latest rollout."""
    for p, actions in enumerate(trainer_actions(trainer)):
        if not actions:
            continue
        counts = {f: 0 for f in ACTION_FAMILIES}
        counts["unknown"] = 0
        for a in actions:
            counts[action_family(layout, int(a))] += 1
        total = float(sum(counts.values())) or 1.0
        row: dict[str, Any] = {
            "step": step,
            "elapsed_s": round(elapsed, 1),
            "seat": p,
            "n_actions": int(total),
        }
        for f, c in counts.items():
            row[f"frac_{f}"] = c / total
        log.write(row)


@dataclass
class StopFlag:
    """Set by a signal handler; polled between updates."""

    requested: bool = False
    signame: str = ""


def install_signal_handlers(flag: StopFlag) -> dict[int, Any]:
    """Make SIGINT/SIGTERM request a clean stop. Returns the previous handlers."""

    def handler(signum, _frame):
        if flag.requested:
            print("\nSecond signal received, exiting immediately.", flush=True)
            sys.exit(130)
        flag.requested = True
        flag.signame = signal.Signals(signum).name
        print(
            f"\n{flag.signame} received. Finishing the current update, "
            "writing a checkpoint, then stopping. Signal again to exit now.",
            flush=True,
        )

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


# ------------------------------------------------------------- training loop


@dataclass
class TrainOptions:
    """How :func:`train` runs. Every interval is in environment steps; 0 disables it.

    With ``out_dir`` unset the loop only trains: no files, no checkpoints, no
    resume. Evaluations still run (and print) if ``eval_every`` is set.
    """

    out_dir: Optional[str] = None
    resume: bool = False
    ckpt_every: int = 200_000
    snapshot_every: int = 1_000_000
    eval_every: int = 500_000
    eval_deals: int = 40
    anchor_games: int = 40
    eval_seed: int = 98765
    past_eval: bool = True  # also play each policy against its own kept snapshots
    max_hours: Optional[float] = None
    log_every: int = 1
    print_every: int = 20
    progress: str = "auto"  # "bar", "log", "none" or "auto"
    final_output: Optional[str] = None
    handle_signals: bool = True
    label: str = ""


@dataclass
class TrainResult:
    total_steps: int
    updates: int
    elapsed_s: float
    stop_reason: str
    last_metrics: dict[str, Any] = field(default_factory=dict)
    final_checkpoint: Optional[str] = None


METRIC_FIELDS = [
    "step", "update", "elapsed_s", "loss", "policy_loss", "value_loss",
    "rl_loss", "sl_loss", "accuracy", "lr", "entropy_coeff", "epsilon",
    "iteration", "infosets", "states", "samples", "league_size",
]
SEAT_METRIC_FIELDS = [
    "loss", "policy_loss", "value_loss", "entropy", "reward", "samples",
    "q_loss", "sl_loss",
]


def _metric_fields(rules: RuleConfig, trainer: Any) -> list[str]:
    fields = list(METRIC_FIELDS)
    for p in range(rules.num_players):
        fields += [f"p{p}_{f}" for f in SEAT_METRIC_FIELDS]
    return fields


def _snapshot_files(out_dir: str) -> list[tuple[int, str]]:
    found = []
    for path in glob.glob(os.path.join(out_dir, "league", "snap_step*.pt")):
        m = re.search(r"snap_step(\d+)\.pt$", path)
        if m:
            found.append((int(m.group(1)), path))
    return sorted(found)


def _setup_league(setup: RunSetup, out: Optional[str], resume: bool) -> Any:
    """Build the snapshot league from the ``league:`` block, if there is one."""
    lcfg = setup.cfg.get("league")
    if not lcfg:
        return None
    from icecream_rl.league.selfplay import LeagueConfig, SnapshotLeague

    trainer = setup.trainer
    if not hasattr(trainer, "set_league"):
        print(
            f"NOTE: {setup.algo_cfg['name']} does not train against league opponents; "
            "ignoring the league block.",
            file=sys.stderr,
        )
        return None
    league = SnapshotLeague(LeagueConfig.from_dict(lcfg))
    trainer.set_league(league)
    if out and resume:
        from icecream_rl.experiments.store import checkpoint_info, load_agent_checkpoint

        temp = league.config.temperature
        if temp is None:
            temp = float(getattr(trainer, "eval_temperature", 0.0))
        device = str(getattr(trainer, "device", "cpu"))
        for step, path in _snapshot_files(out)[-league.config.max_snapshots:]:
            n = checkpoint_info(path).num_policies
            agents = [
                load_agent_checkpoint(path, seat=k, temperature=temp, device=device)
                for k in range(n)
            ]
            league.add_snapshot(f"step{step}", agents)
        if league.snapshot_names:
            print(f"League: reloaded {len(league.snapshot_names)} snapshots.", flush=True)
    return league


def _add_snapshot(trainer: Any, league: Any, step: int, out: Optional[str]) -> None:
    league.add_snapshot(f"step{step}", snapshot_agents(trainer, league.config.temperature))
    if out:
        trainer.save_checkpoint(os.path.join(out, "league", f"snap_step{step}.pt"))


def _write_config_snapshot(setup: RunSetup, opts: TrainOptions, path: str) -> None:
    """Record exactly what this run used, so a result can be traced to its settings."""
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "name": setup.name,
                "seed": setup.cfg.get("seed"),
                "rules": setup.cfg.get("rules", {}),
                "model": setup.cfg.get("model", {}),
                "seat_models": setup.cfg.get("seat_models"),
                "resolved_model_cfgs": setup.model_cfgs,
                "algo": setup.algo_cfg,
                "options": {
                    k: v for k, v in vars(opts).items() if k not in ("handle_signals",)
                },
                "rules_hash": setup.rules.rule_hash(),
                "max_steps": setup.max_steps,
            },
            f,
            sort_keys=False,
        )


def train(setup: RunSetup, opts: TrainOptions) -> TrainResult:
    """Train ``setup.trainer`` up to ``setup.max_steps`` total environment steps.

    The budget is a total, not an increment: a resumed run continues from the
    checkpoint's step count up to the same ``max_steps``.
    """
    trainer, rules = setup.trainer, setup.rules
    out = opts.out_dir
    latest = os.path.join(out, "ckpt_latest.pt") if out else None

    if opts.resume and not out:
        raise ValueError("resume needs a run directory (out_dir)")
    if out:
        os.makedirs(out, exist_ok=True)
        if opts.resume:
            if os.path.exists(latest):
                trainer.load_checkpoint(latest)
                print(f"Resumed from {latest} at {trainer.total_steps:,} steps.", flush=True)
            else:
                print(f"--resume given but {latest} does not exist; starting fresh.", flush=True)
        _write_config_snapshot(setup, opts, os.path.join(out, "config_used.yaml"))

    layout = ActionLayout(rules.num_players, rules.max_slots)
    _, eval_names = policy_agents_names(trainer)
    metric_fields = _metric_fields(rules, trainer)
    logs: list[CsvLog] = []
    metrics_log = eval_log = mix_log = None
    if out:
        metrics_log = CsvLog(os.path.join(out, "metrics.csv"), metric_fields)
        eval_log = CsvLog(os.path.join(out, "eval.csv"), eval_fieldnames(eval_names))
        logs += [metrics_log, eval_log]
        if any(hasattr(trainer, a) for a in ("recent_actions", "buffers", "buffer")):
            mix_log = CsvLog(
                os.path.join(out, "action_mix.csv"),
                ["step", "elapsed_s", "seat", "n_actions"]
                + [f"frac_{f}" for f in (*ACTION_FAMILIES, "unknown")],
            )
            logs.append(mix_log)

    progress = opts.progress
    if progress == "auto":
        progress = "bar" if sys.stdout.isatty() else "log"
    bar = None
    emit: Callable[[str], None] = lambda s: print(s, flush=True)
    if progress == "bar":
        from tqdm import tqdm

        bar = tqdm(
            total=setup.max_steps,
            initial=min(int(trainer.total_steps), setup.max_steps),
            desc=opts.label or f"Training {setup.name}",
            unit="steps",
            leave=bool(out),
        )
        emit = tqdm.write

    league = _setup_league(setup, out, opts.resume)

    flag = StopFlag()
    previous_handlers = install_signal_handlers(flag) if opts.handle_signals else {}

    def next_at(every: int) -> Optional[int]:
        return trainer.total_steps + every if every and every > 0 else None

    start_wall = time.time()
    start_steps = int(trainer.total_steps)
    next_ckpt = next_at(opts.ckpt_every) if out else None
    next_snap = next_at(opts.snapshot_every) if out else None
    next_eval = next_at(opts.eval_every)
    next_league = next_at(league.config.snapshot_every) if league is not None else None
    deadline = start_wall + opts.max_hours * 3600 if opts.max_hours else None
    update = 0
    metrics: dict[str, Any] = {}
    stop_reason = "budget reached"
    final_ckpt: Optional[str] = None

    try:
        while trainer.total_steps < setup.max_steps:
            before = int(trainer.total_steps)
            metrics = trainer.train_step()
            update += 1
            elapsed = time.time() - start_wall
            step = int(metrics.get("steps", trainer.total_steps))
            if step <= before and int(trainer.total_steps) <= before:
                stop_reason = "trainer made no progress"
                break

            if bar is not None:
                bar.update(max(0, min(step, setup.max_steps) - bar.n))
                postfix = {"loss": f"{metrics.get('loss', 0.0):.4f}"}
                if "lr" in metrics:
                    postfix["lr"] = f"{metrics['lr']:.2e}"
                bar.set_postfix(postfix)

            if metrics_log is not None and update % max(1, opts.log_every) == 0:
                row = {"step": step, "update": update, "elapsed_s": round(elapsed, 1)}
                row.update({k: v for k, v in metrics.items() if k in metric_fields})
                if league is not None:
                    row["league_size"] = league.size()
                metrics_log.write(row)
                if mix_log is not None:
                    log_action_mix(trainer, layout, step, mix_log, elapsed)

            if progress == "log" and opts.print_every and update % opts.print_every == 0:
                sps = (step - start_steps) / max(1e-9, elapsed)
                rewards = " ".join(
                    f"p{p}:{metrics[f'p{p}_reward']:+.3f}"
                    for p in range(rules.num_players)
                    if f"p{p}_reward" in metrics
                )
                remaining = max(0, setup.max_steps - step) / sps if sps > 0 else float("nan")
                emit(
                    f"[{step:>12,}/{setup.max_steps:,}] {sps:7.0f} steps/s  "
                    f"loss {metrics.get('loss', 0.0):+.4f}"
                    + (f"  mean reward {rewards}" if rewards else "")
                    + f"  eta {remaining / 3600:5.1f}h"
                )

            if next_eval is not None and step >= next_eval:
                next_eval = step + opts.eval_every
                _run_eval(trainer, rules, opts, step, elapsed, eval_log, emit)

            if next_ckpt is not None and step >= next_ckpt:
                next_ckpt = step + opts.ckpt_every
                trainer.save_checkpoint(latest)

            if next_league is not None and step >= next_league:
                next_league = step + league.config.snapshot_every
                _add_snapshot(trainer, league, step, out)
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
        _restore_signal_handlers(previous_handlers)
        if out:
            # A checkpoint on the way out is the difference between a resumable
            # run and a lost one, so it happens whatever the exit path.
            try:
                trainer.save_checkpoint(latest)
            except Exception as exc:
                print(f"FAILED to write checkpoint {latest}: {exc!r}", file=sys.stderr)
            with open(os.path.join(out, "state.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "name": setup.name,
                        "total_steps": int(trainer.total_steps),
                        "max_steps": setup.max_steps,
                        "updates_this_session": update,
                        "elapsed_s": round(time.time() - start_wall, 1),
                        "stop_reason": stop_reason,
                        "rules_hash": rules.rule_hash(),
                        "num_players": rules.num_players,
                    },
                    f,
                    indent=2,
                )
        for log in logs:
            log.close()

    return TrainResult(
        total_steps=int(trainer.total_steps),
        updates=update,
        elapsed_s=round(time.time() - start_wall, 1),
        stop_reason=stop_reason,
        last_metrics=metrics,
        final_checkpoint=final_ckpt,
    )


def snapshot_agents(trainer: Any, temperature: Optional[float] = None) -> list[Any]:
    """Frozen copies of the current policies, for the league."""
    if hasattr(trainer, "snapshot_agents"):
        return trainer.snapshot_agents()
    if temperature is None:
        temperature = float(getattr(trainer, "eval_temperature", 0.0))
    device = str(getattr(trainer, "device", "cpu"))
    agents = []
    for m in policy_models(trainer):
        frozen = copy.deepcopy(m)
        for p in frozen.parameters():
            p.requires_grad_(False)
        agents.append(NeuralAgent(model=frozen, temperature=temperature, device=device))
    return agents


def policy_agents_names(trainer: Any) -> tuple[int, list[str]]:
    """Number of policies and the names evaluations use for them."""
    if hasattr(trainer, "eval_agents"):
        _, names = trainer.eval_agents()
        return len(names), names
    n = len(policy_models(trainer))
    return n, ([f"seat{p}" for p in range(n)] if n > 1 else ["policy"])


def _run_eval(
    trainer: Any,
    rules: RuleConfig,
    opts: TrainOptions,
    step: int,
    elapsed: float,
    eval_log: Optional[CsvLog],
    emit: Callable[[str], None],
) -> None:
    emit(f"\n--- evaluation at {step:,} steps ---")
    try:
        past = (
            pick_past_snapshots(kept_snapshots(opts.out_dir), step)
            if opts.out_dir and opts.past_eval
            else {}
        )
        ev = evaluate(
            trainer, rules, opts.eval_deals, opts.anchor_games, opts.eval_seed, past
        )
    except Exception as exc:
        emit(f"evaluation failed (continuing): {exc!r}")
        return
    table = ev.pop("_table", "")
    ev["step"] = step
    ev["elapsed_s"] = round(elapsed, 1)
    if eval_log is not None:
        eval_log.write(ev)
    if table:
        emit(table)
    def winrates(opponent: str) -> str:
        found = {k: v for k, v in ev.items() if k.endswith(f"_vs_{opponent}_winrate")}
        return "  ".join(f"{k}={v:.3f}" for k, v in sorted(found.items()))

    anchors = "  ".join(filter(None, (winrates(a) for a in ANCHORS)))
    if anchors:
        emit("  vs anchors: " + anchors)
    for ref in PAST_REFS:
        if winrates(ref):
            emit(f"  vs own snapshot at step {ev[f'{ref}_step']:,} ({ref}): " + winrates(ref))
    errors = {k: v for k, v in ev.items() if k.endswith("_error")}
    for k, v in errors.items():
        emit(f"  {k}: {v}")
    emit("")


# ------------------------------------------------------------------------ CLI


def add_train_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the training options shared by ``run train`` and ``longrun``."""
    parser.add_argument("config", help="Path to the experiment YAML")
    parser.add_argument(
        "--steps", type=int, default=None,
        help="Total environment-step budget (default: budget.total_steps)",
    )
    parser.add_argument(
        "--out", type=str, default=None, help="Run directory (default: runs/<name>)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Also write the final checkpoint to this path when the budget is reached",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue from <run dir>/ckpt_latest.pt"
    )
    parser.add_argument(
        "--max-hours", type=float, default=None,
        help="Wall-clock limit; the run checkpoints and stops when reached",
    )
    parser.add_argument(
        "--ckpt-every", type=int, default=200_000,
        help="Steps between overwrites of ckpt_latest.pt (0: only on exit)",
    )
    parser.add_argument(
        "--snapshot-every", type=int, default=1_000_000,
        help="Steps between kept ckpt_step<N>.pt snapshots (0 disables)",
    )
    parser.add_argument(
        "--eval-every", type=int, default=None,
        help="Steps between evaluations (0 disables; default: eval.every or 500000)",
    )
    parser.add_argument(
        "--eval-deals", type=int, default=None,
        help="Deals in the head-to-head evaluation (default: eval.deals or 40)",
    )
    parser.add_argument(
        "--anchor-games", type=int, default=None,
        help="Games per anchor matchup (default: eval.anchor_games or 40)",
    )
    parser.add_argument(
        "--eval-seed", type=int, default=None,
        help="Seed for evaluation deals (default: eval.seed or 98765)",
    )
    parser.add_argument(
        "--no-past-eval", action="store_true",
        help="Skip the evaluation matches against this run's own kept snapshots",
    )
    parser.add_argument("--device", type=str, default=None, help="Override algo.device")
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed for model initialization (overrides seed)"
    )
    parser.add_argument(
        "--log-every", type=int, default=1,
        help="Write a metrics.csv/action_mix.csv row every N updates",
    )
    parser.add_argument(
        "--print-every", type=int, default=20,
        help="Print a progress line every N updates (log progress mode)",
    )
    parser.add_argument(
        "--progress", choices=["auto", "bar", "log", "none"], default="auto",
        help="Progress display (auto: bar on a terminal, log lines otherwise)",
    )


def _pick(cli_value: Any, cfg_block: dict[str, Any], key: str, default: Any) -> Any:
    if cli_value is not None:
        return cli_value
    return cfg_block.get(key, default)


def run_from_args(args: argparse.Namespace) -> TrainResult:
    """Build and train an experiment from parsed :func:`add_train_arguments` options."""
    cfg = load_config(args.config) or {}
    if args.seed is not None:
        cfg["seed"] = args.seed
    setup = build_run(cfg, max_steps=args.steps, device=args.device)
    ev = cfg.get("eval") or {}
    opts = TrainOptions(
        out_dir=args.out or os.path.join("runs", setup.name),
        resume=args.resume,
        ckpt_every=args.ckpt_every,
        snapshot_every=args.snapshot_every,
        eval_every=int(_pick(args.eval_every, ev, "every", 500_000)),
        eval_deals=int(_pick(args.eval_deals, ev, "deals", 40)),
        anchor_games=int(_pick(args.anchor_games, ev, "anchor_games", 40)),
        eval_seed=int(_pick(args.eval_seed, ev, "seed", 98765)),
        past_eval=not getattr(args, "no_past_eval", False),
        max_hours=args.max_hours,
        log_every=args.log_every,
        print_every=args.print_every,
        progress=args.progress,
        final_output=args.output,
    )

    rules = setup.rules
    layout = ActionLayout(rules.num_players, rules.max_slots)
    n_policies, _ = policy_agents_names(setup.trainer)
    kind = (
        f"{n_policies} independent policies" if n_policies > 1 else "1 policy"
    )
    print(
        f"\n{setup.name}: {setup.algo_cfg['name']} with {kind}, "
        f"{rules.num_players} players, {layout.total_actions}-action space, "
        f"rules {rules.rule_hash()}\n"
        f"budget {setup.max_steps:,} steps, writing to {opts.out_dir}\n"
        f"checkpoint every {opts.ckpt_every:,}, eval every {opts.eval_every:,}"
        + (f", wall limit {opts.max_hours}h" if opts.max_hours else "")
        + "\n",
        flush=True,
    )
    result = train(setup, opts)
    print(
        f"\nStopped: {result.stop_reason} at {result.total_steps:,} steps "
        f"({result.updates} updates this session).\n"
        f"Run directory: {opts.out_dir} (ckpt_latest.pt, metrics.csv, eval.csv, "
        "action_mix.csv)"
        + (f"\nFinal checkpoint: {result.final_checkpoint}" if result.final_checkpoint else "")
        + (
            "\nResume with: --resume"
            if result.stop_reason != "budget reached"
            else ""
        ),
        flush=True,
    )
    return result
