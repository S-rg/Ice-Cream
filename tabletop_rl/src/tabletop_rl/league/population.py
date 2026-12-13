"""Population league: several learners, possibly of different algorithms,
train by playing each other at shared tables, and are rated as they go.

One round:

1. **Matchmaking.** Every game that starts gets a lineup of distinct members:
   current learners, frozen snapshots of past learners, and anchor bots. Each
   seat is an anchor with probability ``anchor_seat_prob``, a snapshot with
   ``snapshot_seat_prob`` (once any exist), and a learner otherwise; every
   table has at least one learner. Learners behind on their decision budget
   are picked more often, so all of them end up with the same amount of
   experience.
2. **Play.** ``num_envs`` games run side by side through the shared
   :class:`MultiSeatCollector`. Each learner chooses actions for all the seats
   it holds in one batched call per seat, and receives only its own
   transitions.
3. **Learn.** After ``steps_per_round`` steps, each learner finishes its update
   with its own algorithm (``end_collect``), from its own experience.
4. **Rate.** Every finished game updates the ratings of everyone at the table
   from the finishing order (:class:`PlackettLuceRatings`). The heuristic
   anchor's rating is fixed, which pins the scale.
5. **Snapshot.** Every ``snapshot_every`` rounds each learner leaves a frozen
   copy in the pool. Snapshots keep being rated, so the learner's rating
   against its own past copies shows real progress, not just a shifting field.

Learning uses each algorithm's usual reward, ``(mean opponent score - own
score) / 10``; the ratings are the scoreboard, not a training signal. Learners
play with their exploration on (epsilon-greedy DQN, NFSP's best-response
games), so their live rating slightly understates them; snapshots play their
evaluation policy.

Run directory: ``config_used.yaml``; ``learners/<id>.pt`` (latest weights,
playable as ``ckpt:`` agent specs); ``snapshots/<id>@r<round>.pt``;
``state.json`` (round, budgets, ratings, snapshot list; what ``resume``
reads); and the logs ``ratings.csv`` (every member's rating after each
logged round, the learning curves), ``learners.csv`` (per-learner training
metrics), ``games.csv`` (lineup and scores of every game) and ``replays/``
(every ``replay_every``-th game, for the visualizer). ``league report`` turns
the directory into an HTML page (:mod:`icecream_rl.league.report`).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field, fields
from typing import Any, Optional

import numpy as np
import yaml

from icecream import RuleConfig
from icecream_rl.league.ratings import PlackettLuceRatings, ranks_from_scores
from icecream_rl.league.remote import RemoteLearner
from icecream_rl.rollout.multiseat import MultiSeatCollector
from icecream_rl.rollout.rewards import compute_final_reward

# Algorithms that implement the learner interface (begin_collect / policy_fn /
# emit / end_collect): the per-seat trainers directly, the on-policy ones
# through OnPolicyLeagueMixin, and the tree-search ones (TreeTrainerBase),
# which play at the tables but learn through train_privately.
LEAGUE_ALGOS = (
    "dqn", "nfsp", "dmc", "tabular_q", "ppo", "a2c", "mappo",
    "boltzmann_dqn", "qpg", "rpg", "rm", "neurd",
    "os_mccfr", "es_mccfr", "deep_cfr", "escher", "cfr_full", "cfr_plus", "dcfr",
)


@dataclass
class PopulationConfig:
    """The ``league:`` block of a population-league config."""

    num_envs: int = 32
    steps_per_round: int = 32
    budget_per_learner: int = 1_000_000  # decisions each learner makes
    snapshot_every: int = 25  # rounds; 0 disables snapshots
    max_snapshots_per_learner: int = 5
    anchors: list[str] = field(default_factory=lambda: ["heuristic", "random"])
    fixed_anchor: Optional[str] = "heuristic"
    anchor_seat_prob: float = 0.15
    snapshot_seat_prob: float = 0.25
    checkpoint_every: int = 25  # rounds; 0 writes checkpoints only on exit
    log_every: int = 1  # rounds between ratings.csv / learners.csv rows
    print_every: int = 10  # rounds between leaderboard printouts; 0 disables
    replay_every: int = 500  # games between saved replays (replays/); 0 disables
    max_replays: int = 50  # the oldest are deleted beyond this
    report_every: int = 100  # rounds between rewrites of report.html (and at exit); 0 disables
    parallel: bool = False  # each learner in its own process (see league/remote.py)
    threads_per_learner: int = 1  # torch threads in each learner's process when parallel
    rating: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Optional[dict[str, Any]]) -> "PopulationConfig":
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"Unknown league options: {unknown}")
        cfg = cls(**d)
        if cfg.anchor_seat_prob < 0 or cfg.snapshot_seat_prob < 0 or (
            cfg.anchor_seat_prob + cfg.snapshot_seat_prob > 1
        ):
            raise ValueError("anchor_seat_prob and snapshot_seat_prob must be >= 0 and sum to <= 1")
        if cfg.fixed_anchor is not None and cfg.fixed_anchor not in cfg.anchors:
            raise ValueError(f"fixed_anchor {cfg.fixed_anchor!r} is not one of the anchors {cfg.anchors}")
        return cfg


@dataclass
class Learner:
    id: str
    index: int
    trainer: Any
    algo: str
    # Budget used: decisions at the tables for learners that learn from play;
    # engine steps of private training for tree-search learners (MCCFR, Deep
    # CFR, ESCHER), whose table decisions go to table_decisions instead.
    decisions: int = 0
    table_decisions: int = 0
    # Private-training allowance not yet spent (negative after a traversal
    # overran it), carried between rounds so budgets stay even.
    credit: float = 0.0
    games: int = 0
    rewards: deque = field(default_factory=lambda: deque(maxlen=500))
    last_metrics: dict[str, float] = field(default_factory=dict)

    @property
    def plays_to_learn(self) -> bool:
        return bool(getattr(self.trainer, "plays_to_learn", True))


@dataclass
class Frozen:
    id: str
    kind: str  # "snapshot" or "anchor"
    agent: Any
    source: Optional[str] = None  # the learner a snapshot was taken from
    round: Optional[int] = None
    path: Optional[str] = None


@dataclass
class LeagueResult:
    rounds: int
    games: int
    elapsed_s: float
    stop_reason: str
    leaderboard: list[dict[str, Any]]


def default_learner_ids(learner_cfgs: list[dict[str, Any]]) -> list[str]:
    """Each learner's id: its ``id`` if given, else its algorithm's name, with
    ``_2``, ``_3``... for repeats (two unnamed DQNs are ``dqn`` and ``dqn_2``).

    Every learner is built separately (its own networks, optimizer, replay
    memory and rating), so the same algorithm can appear any number of times
    with different hyperparameters or models; the id is what tells them apart.
    """
    from icecream_rl.experiments.pipeline import normalize_algo_cfg

    explicit = [lc.get("id") for lc in learner_cfgs]
    dup = sorted({str(i) for i in explicit if i is not None and explicit.count(i) > 1})
    if dup:
        raise ValueError(f"learner ids must be unique; repeated: {dup}")
    taken = {str(i) for i in explicit if i is not None}
    out = []
    for lc, given in zip(learner_cfgs, explicit):
        if given is not None:
            out.append(str(given))
            continue
        base = normalize_algo_cfg({"algo": lc.get("algo")})["name"]
        lid, n = base, 1
        while lid in taken:
            n += 1
            lid = f"{base}_{n}"
        taken.add(lid)
        out.append(lid)
    return out


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_@." else "_" for c in name)


class _RemotePolicy:
    """Policy calls to a learner in another process: counted here, asked with
    ``submit``, answered with ``result`` (see ``MultiSeatCollector.step_many``)."""

    def __init__(self, learner: Learner) -> None:
        self.learner = learner

    def submit(self, seat, idxs, obs, masks, infos):
        l, n = self.learner, len(idxs)
        if l.plays_to_learn:
            l.decisions += n
        else:
            l.table_decisions += n  # plays, but learns elsewhere
        return l.trainer.submit_policy(seat, idxs, obs, masks, infos, count=n if l.plays_to_learn else 0)

    def result(self, pending):
        return pending.result()

    def __call__(self, *args):
        return self.result(self.submit(*args))


class _CopyPolicy:
    """Table play of a tree-search learner (ESCHER, Deep CFR) in another process:
    its table games teach it nothing, so it plays here, from a copy of its
    policy refreshed every round, and its process is free to keep searching."""

    def __init__(self, learner: Learner, rules: RuleConfig) -> None:
        self.learner = learner
        self.rules = rules
        # One recurrent state per (env, seat): the copy is a single agent, but
        # it plays many games at once and must not carry one game's memory
        # into another.
        self._h: dict[tuple[int, int], Any] = {}
        self.refresh()

    def forget(self, env: int) -> None:
        """A new game started in ``env``: drop the memories of the old one."""
        for key in [k for k in self._h if k[0] == env]:
            del self._h[key]

    def refresh(self) -> None:
        self.agent = self.learner.trainer.snapshot_agents()[0]
        self.agent.reset(0, self.rules, int(np.random.default_rng(self.learner.decisions).integers(2**31)))

    def __call__(self, seat, idxs, obs, masks, infos):
        self.learner.table_decisions += len(idxs)
        if isinstance(obs, np.ndarray) and hasattr(self.agent, "act_batch") and \
                getattr(self.agent.caps, "batched", False) and \
                getattr(self.agent.caps, "obs_view", "flat") == "flat":
            return np.asarray(self.agent.act_batch(obs, masks), dtype=np.int64), None
        if not hasattr(self.agent, "hidden_state"):
            return np.array([self.agent.act_player(info, m) for info, m in zip(infos, masks)], dtype=np.int64), None
        actions = np.empty(len(idxs), dtype=np.int64)
        for k, (env, info, m) in enumerate(zip(idxs, infos, masks)):
            key = (int(env), int(seat))
            h = self._h.get(key)
            self.agent.hidden_state = (
                h if h is not None else self.agent.model.initial_state(1, device=self.agent.device)
            )
            actions[k] = self.agent.act_player(info, m)
            self._h[key] = self.agent.hidden_state
        return actions, None


class _Done:
    def __init__(self, value: Any) -> None:
        self.value = value

    def result(self) -> Any:
        return self.value


def _begin(trainer: Any, name: str, *args: Any) -> Any:
    """Start a call: at once in-process, or in the background in a learner's process."""
    if isinstance(trainer, RemoteLearner):
        return trainer.start(name, *args)
    return _Done(getattr(trainer, name)(*args))


def _gather(calls: list[Any]) -> list[Any]:
    return [c.result() if hasattr(c, "result") else c for c in calls]


class PopulationLeague:
    def __init__(
        self,
        cfg: dict[str, Any],
        out_dir: Optional[str] = None,
        resume: bool = False,
        device: Optional[str] = None,
    ) -> None:
        from icecream_rl.agents.registry import build_agent

        self.cfg = cfg
        self.name = cfg.get("name", "league")
        self.rules = RuleConfig(**(cfg.get("rules") or {}))
        self.config = PopulationConfig.from_dict(cfg.get("league"))
        self.out = out_dir
        self.device = device
        seed = cfg.get("seed")
        self.rng = np.random.default_rng(seed)
        self.round = 0
        self.games = 0

        learner_cfgs = cfg.get("learners") or []
        if not learner_cfgs:
            raise ValueError("a league config needs a non-empty 'learners:' list")
        ids = default_learner_ids(learner_cfgs)
        self.learners: list[Learner] = [
            self._build_learner(k, dict(lc, id=lid), seed)
            for k, (lc, lid) in enumerate(zip(learner_cfgs, ids))
        ]
        for l in self.learners:  # parallel: the workers start together; wait for each
            if isinstance(l.trainer, RemoteLearner):
                l.trainer.wait_ready()
        self._learner_ids = {l.id for l in self.learners}
        ids = [l.id for l in self.learners] + list(self.config.anchors)
        if len(set(ids)) != len(ids):
            raise ValueError(f"learner ids and anchor names must be unique, got {ids}")
        if len(ids) < self.rules.num_players:
            raise ValueError(
                f"{self.rules.num_players}-player tables need at least "
                f"{self.rules.num_players} distinct members; this league has "
                f"{len(ids)} ({ids}). Add learners or anchors."
            )

        r = self.config.rating
        self.ratings = PlackettLuceRatings(**r)
        for l in self.learners:
            self.ratings.add(l.id)
        self.anchors: dict[str, Frozen] = {}
        for a in self.config.anchors:
            self.anchors[a] = Frozen(a, "anchor", build_agent(a))
            self.ratings.add(a, fixed=(a == self.config.fixed_anchor))
        self.snapshots: dict[str, Frozen] = {}

        if out_dir and resume:
            self._load_state()

        # Seat lineups of the games in progress (member ids, by seat).
        self.lineups: list[list[str]] = [[] for _ in range(self.config.num_envs)]
        def game_of(i: int) -> Any:
            return self.runner.env.batch_game.games[i]

        for l in self.learners:
            l.trainer.bind_envs(self.config.num_envs, game_of=game_of)
        self.runner = MultiSeatCollector(
            self.rules,
            self.config.num_envs,
            obs_view="flat",
            seed=None if seed is None else int(seed) + 7919,
            lineup_fn=self._lineup,
            on_episode_start=self._on_game_start,
            on_episode_end=self._on_game_end,
            record_actions=bool(self.out and self.config.replay_every),
        )
        self._policy_fns = [self._policy_fn_for(l) for l in self.learners]
        self._emits = [l.trainer.emit for l in self.learners]

    # ------------------------------------------------------------ building

    def _build_learner(self, k: int, lc: dict[str, Any], seed: Any) -> Learner:
        from icecream_rl.experiments.pipeline import (
            _ctor_params,
            _trainer_factory,
            build_run,
            normalize_algo_cfg,
        )

        lid = str(lc["id"])
        algo = normalize_algo_cfg({"algo": lc.get("algo")})
        if algo["name"] not in LEAGUE_ALGOS:
            raise ValueError(
                f"learner {lid!r}: algorithm {algo['name']!r} cannot train in a population "
                f"league yet; supported: {', '.join(LEAGUE_ALGOS)}"
            )
        params, _ = _ctor_params(_trainer_factory(algo["name"]))
        if "shared_policy" in params:
            # A league member is one agent, whichever seat it sits in.
            if algo.get("shared_policy") is False:
                print(f"NOTE: learner {lid!r}: shared_policy forced to true in a league.", file=sys.stderr)
            algo["shared_policy"] = True
        if "num_envs" in params:
            algo["num_envs"] = 1  # the league runs the games; the trainer's own collector idles
        if self.device:
            algo["device"] = self.device
        sub = {
            "name": lid,
            "rules": self.cfg.get("rules") or {},
            "algo": algo,
            "seed": None if seed is None else int(seed) + 101 * (k + 1),
        }
        if lc.get("model") is not None:
            sub["model"] = lc["model"]
        if lc.get("init_from"):
            sub["init_from"] = lc["init_from"]
        if self.config.parallel:
            trainer = RemoteLearner(lid, sub, self.config.budget_per_learner,
                                    threads=self.config.threads_per_learner)
        else:
            trainer = build_run(sub, max_steps=self.config.budget_per_learner).trainer
        return Learner(id=lid, index=k, trainer=trainer, algo=algo["name"])

    def _policy_fn_for(self, learner: Learner):
        trainer = learner.trainer
        if isinstance(trainer, RemoteLearner):
            if not learner.plays_to_learn and trainer.has_model:
                return _CopyPolicy(learner, self.rules)
            return _RemotePolicy(learner)

        if not learner.plays_to_learn:
            def policy_fn(seat, idxs, obs, masks, infos):
                learner.table_decisions += len(idxs)  # plays, but learns elsewhere
                return trainer.policy_fn(seat, idxs, obs, masks, infos)
            return policy_fn

        def policy_fn(seat, idxs, obs, masks, infos):
            learner.decisions += len(idxs)
            trainer.total_steps += len(idxs)
            return trainer.policy_fn(seat, idxs, obs, masks, infos)

        return policy_fn

    # --------------------------------------------------------- matchmaking

    def active_learners(self) -> list[Learner]:
        return [l for l in self.learners if l.decisions < self.config.budget_per_learner]

    def _pick_learners(self, n: int) -> list[Learner]:
        pool = self.active_learners() or list(self.learners)
        if n <= 0 or not pool:
            return []
        dec = np.array([l.decisions for l in pool], dtype=np.float64)
        mean = max(1.0, float(dec.mean()))
        # Learners behind on their budget get picked much more often.
        w = 1.0 / (1.0 + np.maximum(dec - dec.min(), 0.0) / mean) ** 4
        n = min(n, len(pool))
        idx = self.rng.choice(len(pool), size=n, replace=False, p=w / w.sum())
        return [pool[int(i)] for i in idx]

    def _lineup(self, env: int) -> list[Any]:
        p = self.rules.num_players
        c = self.config
        kinds = []
        for _ in range(p):
            r = self.rng.random()
            if r < c.anchor_seat_prob:
                kinds.append("anchor")
            elif r < c.anchor_seat_prob + c.snapshot_seat_prob and self.snapshots:
                kinds.append("snapshot")
            else:
                kinds.append("learner")
        if "learner" not in kinds:
            kinds[int(self.rng.integers(0, p))] = "learner"

        chosen: list[Any] = []  # Learner or Frozen
        learners = self._pick_learners(kinds.count("learner"))
        snaps = list(self.snapshots.values())
        snaps = [snaps[int(i)] for i in self.rng.permutation(len(snaps))]
        anchors = list(self.anchors.values())
        anchors = [anchors[int(i)] for i in self.rng.permutation(len(anchors))]
        queues = {"learner": learners, "snapshot": snaps, "anchor": anchors}
        for kind in kinds:
            q = queues[kind]
            chosen.append(q.pop(0) if q else None)
        # Fill seats whose kind ran out with any distinct member left.
        # Learners that have spent their budget come last; if one is seated
        # anyway it keeps learning, a small overshoot of its budget.
        used = {m.id for m in chosen if m is not None}
        active = self.active_learners()
        spent = [l for l in self.learners if l not in active]
        spare = [
            m for m in (*self._pick_learners(len(self.learners)), *snaps, *anchors, *spent)
            if m.id not in used
        ]
        for s in range(p):
            if chosen[s] is None:
                m = next(m for m in spare if m.id not in used)
                chosen[s] = m
                used.add(m.id)

        order = self.rng.permutation(p)  # random seat positions
        chosen = [chosen[int(i)] for i in order]
        self.lineups[env] = [m.id for m in chosen]
        return [m.index if isinstance(m, Learner) else m.agent for m in chosen]

    # ------------------------------------------------------------- hooks

    def _on_game_start(self, env: int, _seats: list[int]) -> None:
        # Every learner hears about every new game, even with no seat in it, so
        # per-game state left from the previous game in this env is dropped.
        ids = self.lineups[env]
        for l in self.learners:
            l.trainer.on_episode_start(env, [s for s, mid in enumerate(ids) if mid == l.id])
        for fn in getattr(self, "_policy_fns", ()):
            if isinstance(fn, _CopyPolicy):
                fn.forget(env)

    def _on_game_end(self, env: int, _controllers: list[Any], scores: np.ndarray) -> None:
        ids = self.lineups[env]
        ranks = ranks_from_scores(scores)
        self.ratings.update(ids, ranks)
        for mid in ids:
            # A snapshot evicted while this game was running still took part in
            # the update above, but it has left the league.
            if self.kind_of(mid) == "evicted":
                self.ratings.table.pop(mid, None)
        self.games += 1
        by_id = {l.id: l for l in self.learners}
        for seat, mid in enumerate(ids):
            l = by_id.get(mid)
            if l is not None:
                l.games += 1
                l.rewards.append(compute_final_reward(scores, seat=seat))
        c = self.config
        if self.out and c.replay_every and self.games % c.replay_every == 0:
            self._save_replay(env, ids, scores)
        if self._games_log is not None:
            row: dict[str, Any] = {"round": self.round, "game": self.games}
            for seat, mid in enumerate(ids):
                row[f"seat{seat}"] = mid
                row[f"score{seat}"] = float(scores[seat])
            self._games_log.write(row)

    _games_log: Any = None

    def close(self) -> None:
        """Stop the learners' processes (parallel leagues); a no-op otherwise."""
        for l in self.learners:
            if isinstance(l.trainer, RemoteLearner):
                l.trainer.close()

    def _write_report(self) -> None:
        from icecream_rl.league.report import write_report

        if not os.path.exists(self._paths()["state"]):
            self.save()
        try:
            write_report(self.out)
        except Exception as exc:  # a report must never stop a run
            print(f"NOTE: could not write report.html: {exc!r}", file=sys.stderr)

    def _save_replay(self, env: int, ids: list[str], scores: np.ndarray) -> None:
        from icecream.replay import SavedGame

        winner = int(np.argmin(scores))
        game = SavedGame(
            metadata={
                "title": f"{self.name}: round {self.round}, game {self.games:,}",
                "round": self.round, "game": self.games,
                "scores": [float(s) for s in scores], "winner": winner, "winner_name": ids[winner],
                "kinds": [self.kind_of(m) for m in ids],
                "ratings": [round(self.ratings.get(m).ordinal, 2) if m in self.ratings.table else None
                            for m in ids],
            },
            rules=self.rules, seed=self.runner.game_seeds[env], player_names=list(ids),
            actions=list(self.runner.action_log[env]),
        )
        folder = os.path.join(self.out, "replays")
        game.save(os.path.join(folder, f"r{self.round:06d}_g{self.games:09d}.json"))
        saved = sorted(f for f in os.listdir(folder) if f.endswith(".json"))
        for old in saved[: max(0, len(saved) - self.config.max_replays)]:
            os.remove(os.path.join(folder, old))

    # ------------------------------------------------------------ rounds

    def play_round(self) -> dict[str, dict[str, float]]:
        """Play ``steps_per_round`` steps of every game, then let each learner learn."""
        before = {l.id: l.decisions for l in self.learners}
        for l in self.learners:
            l.trainer.begin_collect()
        for _ in range(self.config.steps_per_round):
            self.runner.step_many(self._policy_fns, self._emits)
        out = {}
        for l, m in zip(self.learners, _gather([_begin(l.trainer, "end_collect") for l in self.learners])):
            l.last_metrics = out[l.id] = m

        # Tree-search learners train privately, on the same number of engine
        # steps the average game-playing learner just used.
        private = [l for l in self.learners if not l.plays_to_learn and l in self.active_learners()]
        if private:
            players = [l for l in self.learners if l.plays_to_learn]
            if players:
                allowance = float(np.mean([l.decisions - before[l.id] for l in players]))
            else:
                allowance = self.config.num_envs * self.config.steps_per_round / self.rules.num_players
            allowance = max(1, int(round(allowance)))
            for l in private:
                if isinstance(l.trainer, RemoteLearner):
                    # In its process, in the background during the next round:
                    # count what the last round's job used, then start this one.
                    self._collect_private(l)
                    l.credit += allowance
                    if l.credit >= 1:  # paid for when its steps are counted
                        l.trainer.start_private(int(l.credit))
                else:
                    l.credit += allowance
                    used = l.trainer.train_privately(int(l.credit)) if l.credit >= 1 else 0
                    l.credit -= used
                    l.decisions += used
                    l.last_metrics = l.trainer.metrics()
                out[l.id] = l.last_metrics
        self.round += 1
        if self.config.snapshot_every and self.round % self.config.snapshot_every == 0:
            self.take_snapshots()
        return out

    def _collect_private(self, l: Learner) -> None:
        """Count the background private training of a learner in a process."""
        used, l.last_metrics = l.trainer.private_result()
        l.credit -= used
        l.decisions += used
        fn = self._policy_fns[l.index] if hasattr(self, "_policy_fns") else None
        if isinstance(fn, _CopyPolicy):
            fn.refresh()

    def take_snapshots(self) -> None:
        from icecream_rl.experiments.pipeline import snapshot_agents

        for l in self.learners:
            sid = f"{l.id}@r{self.round}"
            agent = snapshot_agents(l.trainer)[0]
            path = None
            if self.out:
                path = os.path.join(self.out, "snapshots", _safe(sid) + ".pt")
                l.trainer.save_checkpoint(path)
            self.snapshots[sid] = Frozen(sid, "snapshot", agent, source=l.id, round=self.round, path=path)
            cur = self.ratings.get(l.id)
            self.ratings.add(sid, mu=cur.mu, sigma=cur.sigma)  # starts where the learner is now
            mine = [s for s in self.snapshots.values() if s.source == l.id]
            for old in mine[: max(0, len(mine) - self.config.max_snapshots_per_learner)]:
                self.snapshots.pop(old.id)
                self.ratings.table.pop(old.id, None)
                if old.path and os.path.exists(old.path):
                    os.remove(old.path)  # keep disk use bounded on long runs

    # --------------------------------------------------------- reporting

    def kind_of(self, member: str) -> str:
        if member in self.anchors:
            return "anchor"
        if member in self.snapshots:
            return "snapshot"
        if member in self._learner_ids:
            return "learner"
        return "evicted"

    def leaderboard(self) -> list[dict[str, Any]]:
        by_id = {l.id: l for l in self.learners}
        rows = []
        for mid, r in self.ratings.leaderboard():
            row = {
                "member": mid, "kind": self.kind_of(mid), "rating": round(r.ordinal, 2),
                "mu": round(r.mu, 2), "sigma": round(r.sigma, 2), "games": r.games,
            }
            l = by_id.get(mid)
            if l is not None:
                row["decisions"] = l.decisions
                row["mean_reward"] = round(float(np.mean(l.rewards)), 4) if l.rewards else None
            rows.append(row)
        return rows

    def format_leaderboard(self, elapsed: float) -> str:
        budget = self.config.budget_per_learner
        lines = [
            f"Round {self.round} | {self.games:,} games | {elapsed / 60:.1f} min",
            f"  {'#':>2}  {'member':<22} {'kind':<8} {'rating':>7} {'mu':>7} {'sigma':>6} {'games':>7}  budget",
        ]
        for k, row in enumerate(self.leaderboard(), 1):
            extra = ""
            if "decisions" in row:
                extra = f"  {100.0 * row['decisions'] / budget:5.1f}%"
            lines.append(
                f"  {k:>2}  {row['member']:<22} {row['kind']:<8} {row['rating']:>7.2f} "
                f"{row['mu']:>7.2f} {row['sigma']:>6.2f} {row['games']:>7}{extra}"
            )
        return "\n".join(lines)

    # -------------------------------------------------------- persistence

    def _paths(self) -> dict[str, str]:
        assert self.out
        return {
            "state": os.path.join(self.out, "state.json"),
            "config": os.path.join(self.out, "config_used.yaml"),
            "learners_dir": os.path.join(self.out, "learners"),
            "ratings": os.path.join(self.out, "ratings.csv"),
            "learner_log": os.path.join(self.out, "learners.csv"),
            "games": os.path.join(self.out, "games.csv"),
        }

    def save(self) -> None:
        for l in self.learners:  # background private training is finished and counted first
            if isinstance(l.trainer, RemoteLearner) and not l.plays_to_learn:
                self._collect_private(l)
        if not self.out:
            return
        paths = self._paths()
        os.makedirs(paths["learners_dir"], exist_ok=True)
        _gather([_begin(l.trainer, "save_checkpoint", os.path.join(paths["learners_dir"], _safe(l.id) + ".pt"))
                 for l in self.learners])
        state = {
            "round": self.round,
            "games": self.games,
            "rules_hash": self.rules.rule_hash(),
            "learners": {l.id: {"algo": l.algo, "decisions": l.decisions, "games": l.games,
                                "table_decisions": l.table_decisions, "credit": l.credit}
                         for l in self.learners},
            "snapshots": [
                {"id": s.id, "source": s.source, "round": s.round, "path": s.path}
                for s in self.snapshots.values()
            ],
            "ratings": self.ratings.to_dict(),
        }
        tmp = paths["state"] + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, paths["state"])

    def _load_state(self) -> None:
        from icecream_rl.experiments.store import load_agent_checkpoint

        paths = self._paths()
        if not os.path.exists(paths["state"]):
            print(f"--resume given but {paths['state']} does not exist; starting fresh.", flush=True)
            return
        with open(paths["state"], encoding="utf-8") as f:
            state = json.load(f)
        if state.get("rules_hash") != self.rules.rule_hash():
            raise ValueError("the league in this run directory was played under different rules")
        saved = state.get("learners", {})
        for l in self.learners:
            if l.id not in saved:
                print(f"NOTE: learner {l.id!r} is new to this league; it starts fresh.", flush=True)
                continue
            l.trainer.load_checkpoint(os.path.join(paths["learners_dir"], _safe(l.id) + ".pt"))
            l.decisions = int(saved[l.id]["decisions"])
            l.games = int(saved[l.id]["games"])
            l.table_decisions = int(saved[l.id].get("table_decisions", 0))
            l.credit = float(saved[l.id].get("credit", 0.0))
        self.round = int(state.get("round", 0))
        self.games = int(state.get("games", 0))
        self.ratings.load_dict(state.get("ratings", {}))
        for a in self.anchors:
            self.ratings.add(a, fixed=(a == self.config.fixed_anchor))
        for l in self.learners:
            self.ratings.add(l.id)
        for s in state.get("snapshots", []):
            if s.get("path") and os.path.exists(s["path"]):
                agent = load_agent_checkpoint(s["path"], device=self.device or "cpu")
                self.snapshots[s["id"]] = Frozen(
                    s["id"], "snapshot", agent, source=s.get("source"),
                    round=s.get("round"), path=s["path"],
                )
            else:
                self.ratings.table.pop(s["id"], None)
        print(
            f"Resumed league at round {self.round} ({self.games:,} games, "
            f"{len(self.snapshots)} snapshots).",
            flush=True,
        )

    # --------------------------------------------------------------- run

    def run(
        self,
        max_rounds: Optional[int] = None,
        max_hours: Optional[float] = None,
        handle_signals: bool = True,
        quiet: bool = False,
    ) -> LeagueResult:
        from icecream_rl.experiments.pipeline import (
            CsvLog,
            StopFlag,
            _restore_signal_handlers,
            install_signal_handlers,
        )

        c = self.config
        logs: list[Any] = []
        ratings_log = learner_log = None
        if self.out:
            paths = self._paths()
            os.makedirs(self.out, exist_ok=True)
            with open(paths["config"], "w", encoding="utf-8") as f:
                yaml.safe_dump(self.cfg, f, sort_keys=False)
            ratings_log = CsvLog(paths["ratings"], ["round", "games", "member", "kind", "rating",
                                                    "mu", "sigma", "member_games"])
            learner_log = CsvLog(paths["learner_log"], [
                "round", "learner", "algo", "decisions", "games", "mean_reward", "loss",
                "rl_loss", "sl_loss", "epsilon", "lr", "states",
            ])
            seat_cols = [f"{k}{s}" for s in range(self.rules.num_players) for k in ("seat", "score")]
            self._games_log = CsvLog(paths["games"], ["round", "game", *seat_cols])
            logs = [ratings_log, learner_log, self._games_log]

        flag = StopFlag()
        previous = install_signal_handlers(flag) if handle_signals else {}
        start = time.time()
        start_round = self.round
        stop_reason = "budget reached"
        try:
            while True:
                if not self.active_learners():
                    stop_reason = "budget reached"
                    break
                if max_rounds is not None and self.round - start_round >= max_rounds:
                    stop_reason = "round limit"
                    break
                if max_hours is not None and time.time() - start >= max_hours * 3600:
                    stop_reason = "time limit"
                    break
                if flag.requested:
                    stop_reason = f"stopped by {flag.signame}"
                    break

                metrics = self.play_round()

                if self.out and c.log_every and self.round % c.log_every == 0:
                    for row in self.leaderboard():
                        ratings_log.write({
                            "round": self.round, "games": self.games, "member": row["member"],
                            "kind": row["kind"], "rating": row["rating"], "mu": row["mu"],
                            "sigma": row["sigma"], "member_games": row["games"],
                        })
                    for l in self.learners:
                        m = metrics[l.id]
                        learner_log.write({
                            "round": self.round, "learner": l.id, "algo": l.algo,
                            "decisions": l.decisions, "games": l.games,
                            "mean_reward": float(np.mean(l.rewards)) if l.rewards else "",
                            **{k: m.get(k, "") for k in ("loss", "rl_loss", "sl_loss", "epsilon", "lr", "states")},
                        })
                if self.out and c.checkpoint_every and self.round % c.checkpoint_every == 0:
                    self.save()
                if self.out and c.report_every and self.round % c.report_every == 0:
                    self._write_report()
                if not quiet and c.print_every and self.round % c.print_every == 0:
                    print(self.format_leaderboard(time.time() - start), flush=True)
        finally:
            self.save()
            if self.out and c.report_every:
                self._write_report()
            for log in logs:
                log.close()
            self._games_log = None
            if handle_signals:
                _restore_signal_handlers(previous)

        elapsed = time.time() - start
        if not quiet:
            print(self.format_leaderboard(elapsed), flush=True)
            print(f"League stopped: {stop_reason}.", flush=True)
        return LeagueResult(self.round, self.games, round(elapsed, 1), stop_reason, self.leaderboard())
