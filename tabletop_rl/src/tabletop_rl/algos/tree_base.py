"""Shared plumbing for learners that train by walking the game tree themselves
(CFR, MCCFR, Deep CFR, ESCHER) instead of learning from the games they play.

Such a learner needs ``clone`` (to branch) and ``infostate_key`` (tabular
methods) from the game. Its work is measured in **engine steps** (``clone`` and
``step`` calls during traversals), the unit the game-playing learners' budgets
are counted in, so a league can give every learner the same computation.

The work is a generator (``_work()``) that yields the engine steps of each
traversal and keeps its place between calls. :meth:`train_privately` runs it for
a given number of steps (what the population league does every round), and
:meth:`train_step` runs exactly one iteration.

In a league these learners sit at tables and are rated like everyone else,
playing their current average policy, but learn nothing from those games
(``plays_to_learn = False``).

Chance: with explicit chance nodes (``chance_outcomes``/``apply_chance``) a
traversal either enumerates them (exact methods) or samples one outcome per
chance node visited. A game that deals internally at ``reset`` is sampled once
per traversal, by dealing a fresh game: every branch of that traversal then sees
the same deal (public-chance-style correlated sampling).
"""

from __future__ import annotations

from typing import Any, Callable, Iterator, Optional

import numpy as np

from tabletop_rl.algos.base import Trainer, table_policy
from tabletop_rl.core.game import CHANCE, Game, capabilities_of

ITERATION_DONE = object()
PAUSE = 0  # yielded between gradient steps so a league can interleave work (counts as no engine steps)

# Generic experiment keys the tree learners accept and ignore.
_IGNORED = ("model", "shared_policy", "num_envs", "rollout_steps", "opponents", "reward_scale", "shaping_weight",
            "seat_model_cfgs")


class TraversalBudgetExceeded(RuntimeError):
    pass


class TreeLearner(Trainer):
    """Base for tree-walking learners. Subclasses implement ``_work`` and ``average_policy``."""

    plays_to_learn = False
    eval_temperature = 1.0  # average policies are mixed strategies
    required_capabilities: tuple[str, ...] = ("clone", "infostate_key")

    def __init__(self, make_game: Callable[[], Game], max_nodes_per_traversal: int = 2_000_000, **kw: Any) -> None:
        for k in _IGNORED:
            kw.pop(k, None)
        kw.setdefault("max_total_steps", 0)
        super().__init__(make_game, **kw)
        self.explicit_chance = "explicit_chance" in capabilities_of(make_game())
        self.max_nodes = int(max_nodes_per_traversal)
        self.iteration = 0
        self._nodes = 0
        self._gen: Optional[Iterator[Any]] = None

    # ------------------------------------------------------------ engine

    def new_game(self) -> Game:
        g = self.make_game()
        g.reset(int(self.rng.integers(0, 2**31 - 1)))
        return g

    def begin_traversal(self) -> None:
        self._nodes = 0

    def _count(self) -> None:
        self._nodes += 1
        if self._nodes > self.max_nodes:
            raise TraversalBudgetExceeded(
                f"{self.algo_name}: one traversal took more than {self.max_nodes:,} engine steps. Methods that "
                "explore every action grow exponentially with game length; use a smaller game, a sampling "
                "method (os_mccfr), or raise max_nodes_per_traversal."
            )

    def child(self, game: Game, action: int) -> Game:
        """``game`` after ``action`` (a decision or a chance outcome), on a copy."""
        g = game.clone()
        if g.current_player() == CHANCE:
            g.apply_chance(int(action))
            self._count()
        else:
            self.step(g, action)
        return g

    def step(self, game: Game, action: int) -> None:
        game.step(int(action))
        self._count()

    def sample_chance(self, game: Game) -> None:
        """Sample one outcome at each chance node until a decision or the end (in place)."""
        while game.current_player() == CHANCE:
            outs = game.chance_outcomes()
            p = np.asarray([q for _, q in outs], dtype=np.float64)
            game.apply_chance(outs[int(self.rng.choice(len(outs), p=p / p.sum()))][0])
            self._count()

    def end_traversal(self) -> int:
        n, self._nodes = self._nodes, 0
        self.total_steps += n
        return n

    @staticmethod
    def payoffs(game: Game) -> np.ndarray:
        return np.asarray(game.returns(), dtype=np.float64)

    @staticmethod
    def legal_of(game: Game) -> np.ndarray:
        return np.flatnonzero(game.legal_mask())

    # ----------------------------------------------------------- driving

    def _work(self) -> Iterator[Any]:
        """Yield the engine steps of each traversal, forever; ``ITERATION_DONE`` after each iteration."""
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
        return {"iteration": float(self.iteration), "steps": float(self.total_steps)}

    # ------------------------------------------------- playing at league tables
    # Tree learners sit at league tables and play their current average policy,
    # but learn nothing from those games (``plays_to_learn = False``).

    uses_live_games = True  # policy_fn reads infostate keys from ctx.game(env)

    def bind_envs(self, num_envs: int) -> None:
        pass

    def on_episode_start(self, env: int, learner_seats: list[int]) -> None:
        pass

    def begin_collect(self) -> None:
        self._table_cache = None  # the policy may have moved since the last round

    def emit(self, t: Any) -> None:
        pass

    def end_collect(self) -> dict[str, float]:
        return self.metrics()

    def policy_fn(self, seat: int, idxs: list[int], obs: list[Any], masks: np.ndarray, ctx: Any):
        table = getattr(self, "_table_cache", None)
        if table is None:
            table = self._table_cache = self.average_policy()
        acts = np.zeros(len(idxs), dtype=np.int64)
        for j, i in enumerate(idxs):
            legal = np.flatnonzero(masks[j])
            p = table.get(ctx.game(i).infostate_key(seat))
            p = p[legal] if p is not None else np.ones(len(legal))
            p = p / p.sum() if p.sum() > 0 else np.full(len(legal), 1.0 / len(legal))
            acts[j] = legal[int(self.rng.choice(len(legal), p=p))]
        return acts, None

    # ------------------------------------------------------------ policies

    def average_policy(self) -> dict[str, np.ndarray]:
        """``{infostate key: probabilities over the action space}``."""
        raise NotImplementedError

    def policies(self) -> list[dict[str, Any]]:
        p = table_policy("policy", self.average_policy(), 1.0)
        p["key"] = "infostate"
        return [p]

    def trainer_state(self) -> dict[str, Any]:
        return {"iteration": self.iteration}

    def load_trainer_state(self, state: dict[str, Any], policies: list[dict[str, Any]]) -> None:
        self.iteration = int(state.get("iteration", 0))
        self._gen = None  # restart the interrupted iteration


class Reservoir:
    """Reservoir sampling over named numpy arrays (Deep CFR / ESCHER memories)."""

    def __init__(self, capacity: int, rng: np.random.Generator, object_fields: tuple[str, ...] = ("obs",)) -> None:
        self.capacity = int(capacity)
        self.rng = rng
        self.object_fields = object_fields  # stored as Python objects (observations of any space)
        self.data: dict[str, np.ndarray] = {}
        self.size = 0
        self.seen = 0

    def __len__(self) -> int:
        return self.size

    def add(self, **row: Any) -> None:
        if not self.data:
            for k, v in row.items():
                if k in self.object_fields:
                    self.data[k] = np.empty(self.capacity, dtype=object)
                    continue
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

    def state(self) -> dict[str, Any]:
        return {"data": {k: v[: self.size].copy() for k, v in self.data.items()}, "seen": self.seen}

    def load_state(self, s: dict[str, Any]) -> None:
        data = s.get("data") or {}
        self.clear()
        if not data:
            return
        n = len(next(iter(data.values())))
        for k, v in data.items():
            if k in self.object_fields:
                self.data[k] = np.empty(self.capacity, dtype=object)
            else:
                self.data[k] = np.zeros((self.capacity, *v.shape[1:]), dtype=v.dtype)
            self.data[k][:n] = v[: self.capacity]
        self.size = min(n, self.capacity)
        self.seen = int(s.get("seen", n))


class NeuralTreeLearner(TreeLearner):
    """A tree learner whose playable policy is a network (``self.model``, built from ``model:``)."""

    default_model: dict[str, Any] = {"critic": None}

    def __init__(self, make_game: Callable[[], Game], model: Optional[dict[str, Any]] = None, **kw: Any) -> None:
        super().__init__(make_game, **kw)
        from tabletop_rl.algos.base import build_models

        self.model_cfg = dict(model or {})
        self.model = build_models(self.spec, self.model_cfg, 1, default=self.default_model)[0].to(self.device)
        self.model.eval()

    def build_net(self, cfg: Optional[dict[str, Any]]) -> Any:
        """Another network for this game: ``cfg`` if given, else the policy's architecture."""
        from tabletop_rl.algos.base import build_models

        return build_models(self.spec, dict(cfg) if cfg else self.model_cfg, 1,
                            default=self.default_model)[0].to(self.device)

    def obs_batch(self, obs: Any) -> Any:
        from tabletop_rl.core.spaces import collate

        return collate(self.spec.obs_space, list(obs), self.device)

    def raw_outputs(self, net: Any, obs: list[Any]) -> np.ndarray:
        """A network's per-action outputs (its ``q`` head, else its unmasked logits) for observations."""
        import torch

        from tabletop_rl.algos.seat_base import q_values

        net.eval()
        with torch.no_grad():
            allm = torch.ones((len(obs), self.num_actions), dtype=torch.bool, device=self.device)
            return q_values(net, self.obs_batch(obs), allm, masked=False).cpu().numpy()

    uses_live_games = False

    def policy_fn(self, seat: int, idxs: list[int], obs: list[Any], masks: np.ndarray, ctx: Any):
        import torch

        was = self.model.training
        self.model.eval()
        with torch.no_grad():
            m = torch.as_tensor(np.asarray(masks), dtype=torch.bool, device=self.device)
            probs = torch.softmax(self.model(self.obs_batch(obs), None, m).logits, -1).cpu().numpy()
        self.model.train(was)
        acts = np.zeros(len(idxs), dtype=np.int64)
        for j in range(len(idxs)):
            legal = np.flatnonzero(masks[j])
            p = probs[j][legal]
            p = p / p.sum() if p.sum() > 0 else np.full(len(legal), 1.0 / len(legal))
            acts[j] = legal[int(self.rng.choice(len(legal), p=p))]
        return acts, None

    def policies(self) -> list[dict[str, Any]]:
        from tabletop_rl.algos.base import neural_policy

        return [neural_policy("policy", self.model, 1.0)]

    def load_trainer_state(self, state: dict[str, Any], policies: list[dict[str, Any]]) -> None:
        super().load_trainer_state(state, policies)
        self.model.load_state_dict(policies[0]["state_dict"])
