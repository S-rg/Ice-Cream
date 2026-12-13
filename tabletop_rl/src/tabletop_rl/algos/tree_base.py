"""Shared plumbing for learners that train by simulating the game themselves
(MCCFR, Deep CFR, ESCHER) instead of learning from the games they play.

Such a learner walks the game tree from fresh deals, branching on
``Game.copy()``. Its work is measured in **engine steps** (``Game.step`` calls),
the same unit the game-playing learners' budgets are counted in, so a league
can give every learner the same amount of computation.

The work is written as a generator (``_work()``) that yields the engine steps
of each traversal and keeps its place between calls. That makes it divisible:
:meth:`train_privately` runs it for a given number of steps (what the
population league does every round), and :meth:`train_step` runs exactly one
iteration (what ``train`` does).

In a league these learners sit at tables and are rated like everyone else,
playing their current average policy, but they learn nothing from those games
(``plays_to_learn = False``): ``emit`` ignores the transitions and the league
calls ``train_privately`` instead.

Chance: this engine deals and shuffles at ``reset``, so a traversal samples
chance once, by dealing a fresh game, and every branch of that traversal sees
the same deck order. Each chance outcome is still drawn from the right
distribution; the samples are correlated across branches, as in public-chance
sampling, rather than drawn afresh at every chance node of every branch.
"""

from __future__ import annotations

import os
from typing import Any, Iterator, Optional

import numpy as np
import torch

from icecream import (
    ACTION_LAYOUT_VERSION,
    INFOSET_SCHEMA_VERSION,
    ActionLayout,
    Game,
    RuleConfig,
    __version__ as icecream_ver,
)
from icecream_rl.algos.base import CheckpointManifest, Trainer, check_flat_obs_version
from icecream_rl.rollout.rewards import compute_final_reward

ITERATION_DONE = object()  # what _work() yields after the last traversal of an iteration
# What _work() yields between gradient steps when it fits networks: no engine
# steps, just a point where a caller may interleave other work (a parallel
# league answers this learner's table requests there).
PAUSE = 0


class TraversalBudgetExceeded(RuntimeError):
    pass


class TreeTrainerBase(Trainer):
    """Base for tree-search learners. Subclasses implement ``_work`` and the
    policy accessors (``eval_agents``, ``snapshot_agents``, ``_act``)."""

    plays_to_learn = False
    eval_temperature = 1.0  # average policies are mixed strategies

    def __init__(
        self,
        rules: Optional[RuleConfig],
        seed: Optional[int],
        device: str,
        max_nodes_per_traversal: int,
    ) -> None:
        self.rules = rules if rules is not None else RuleConfig()
        self.num_players = self.rules.num_players
        self.num_actions = ActionLayout(self.rules.num_players, self.rules.max_slots).total_actions
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)
        self.max_nodes = int(max_nodes_per_traversal)
        self.total_steps = 0
        self.iteration = 0
        self._nodes = 0
        self._gen: Optional[Iterator[Any]] = None

    # ------------------------------------------------------------ engine

    def new_game(self) -> Game:
        g = Game(self.rules)
        g.reset(int(self.rng.integers(0, 2**31 - 1)))
        return g

    def begin_traversal(self) -> None:
        self._nodes = 0

    def child(self, game: Game, action: int) -> Game:
        """``game`` after ``action``, on a copy (one engine step)."""
        g = game.copy()
        self.step(g, action)
        return g

    def step(self, game: Game, action: int) -> None:
        game.step(int(action))
        self._nodes += 1
        if self._nodes > self.max_nodes:
            raise TraversalBudgetExceeded(
                f"{self.algo_name}: one traversal took more than {self.max_nodes:,} engine steps. "
                "Methods that explore every action of the traversing player grow exponentially "
                "with game length; use small rule variants (e.g. max_turns: 4, initial_slots: 2) "
                "or raise max_nodes_per_traversal."
            )

    def end_traversal(self) -> int:
        n, self._nodes = self._nodes, 0
        self.total_steps += n
        return n

    def payoffs(self, game: Game) -> np.ndarray:
        scores = game.returns()
        return np.array([compute_final_reward(scores, seat=p) for p in range(self.num_players)])

    @staticmethod
    def legal_of(game: Game) -> np.ndarray:
        return np.flatnonzero(game.legal_mask())

    # ----------------------------------------------------------- driving

    def _work(self) -> Iterator[Any]:
        """Yield the engine steps of each traversal, forever; yield
        ``ITERATION_DONE`` after the last traversal of each iteration."""
        raise NotImplementedError

    def _advance(self) -> Any:
        if self._gen is None:
            self._gen = self._work()
        return next(self._gen)

    def train_privately(self, engine_steps: int) -> int:
        """Run for at least ``engine_steps`` engine steps (whole traversals); return the steps used."""
        used = 0
        while used < engine_steps:
            out = self._advance()
            if out is not ITERATION_DONE:
                used += int(out)
        return used

    def train_step(self) -> dict[str, float]:
        """One full iteration."""
        while self._advance() is not ITERATION_DONE:
            pass
        return self.metrics()

    def metrics(self) -> dict[str, float]:
        return {"loss": 0.0, "iteration": float(self.iteration), "steps": float(self.total_steps)}

    # ------------------------------------------- league learner interface

    def learner_of(self, seat: int) -> int:
        return 0

    def bind_envs(self, num_envs: int, game_of: Any = None) -> None:
        pass

    def on_episode_start(self, env: int, learner_seats: list[int]) -> None:
        pass

    def begin_collect(self) -> None:
        pass

    def policy_fn(self, seat, idxs, obs, masks, infos):
        return self._act(obs, masks, infos), None

    def emit(self, t: Any) -> None:
        pass  # learns from its own traversals, not from league games

    def end_collect(self) -> dict[str, float]:
        return self.metrics()

    def _act(self, obs: np.ndarray, masks: np.ndarray, infos: list) -> np.ndarray:
        """Sample actions from the current average policy."""
        raise NotImplementedError

    def eval_agents(self) -> tuple[list[Any], list[str]]:
        return [self.policy_agent(frozen=False)], ["policy"]

    def snapshot_agents(self) -> list[Any]:
        return [self.policy_agent(frozen=True)]

    def policy_agent(self, frozen: bool) -> Any:
        raise NotImplementedError

    # -------------------------------------------------------- checkpoints

    def _manifest(self, model_name: str, config: dict, obs_view: str, hparams: dict) -> CheckpointManifest:
        return CheckpointManifest(
            model_name=model_name, config=config, obs_view=obs_view,
            icecream_version=icecream_ver, action_layout_version=ACTION_LAYOUT_VERSION,
            infoset_schema_version=INFOSET_SCHEMA_VERSION, rules_hash=self.rules.rule_hash(),
            total_steps=self.total_steps, algo_name=self.algo_name,
            hparams={"iteration": self.iteration, "num_actions": self.num_actions, **hparams},
        )

    def _write(self, path: str, data: dict[str, Any]) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(data, path)

    def _read(self, path: str) -> dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device)
        m = ckpt["manifest"]
        check_flat_obs_version(m)
        if m.get("algo_name") != self.algo_name:
            raise ValueError(f"{path} is not a {self.algo_name} checkpoint")
        if m.get("rules_hash") != self.rules.rule_hash():
            raise ValueError(f"{self.algo_name} checkpoint was trained under different rules")
        self.iteration = int(m["hparams"].get("iteration", 0))
        self.total_steps = int(m.get("total_steps", 0))
        self._gen = None  # restart the interrupted iteration
        return ckpt


class Reservoir:
    """Reservoir sampling over named numpy arrays (Deep CFR / ESCHER memories)."""

    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        self.capacity = int(capacity)
        self.rng = rng
        self.data: dict[str, np.ndarray] = {}
        self.size = 0
        self.seen = 0

    def __len__(self) -> int:
        return self.size

    def add(self, **row: Any) -> None:
        if not self.data:
            for k, v in row.items():
                v = np.asarray(v)
                self.data[k] = np.zeros((self.capacity, *v.shape), dtype=v.dtype)
        if self.size < self.capacity:
            idx = self.size
            self.size += 1
        else:
            idx = int(self.rng.integers(0, self.seen + 1))
            if idx >= self.capacity:
                self.seen += 1
                return
        for k, v in row.items():
            self.data[k][idx] = v
        self.seen += 1

    def sample(self, n: int) -> dict[str, np.ndarray]:
        idx = self.rng.choice(self.size, size=min(n, self.size), replace=False)
        return {k: v[idx] for k, v in self.data.items()}

    def all(self) -> dict[str, np.ndarray]:
        return {k: v[: self.size] for k, v in self.data.items()}

    def clear(self) -> None:
        self.size = 0
        self.seen = 0
