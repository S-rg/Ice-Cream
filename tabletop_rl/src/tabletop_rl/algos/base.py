"""Trainer base classes and the checkpoint format.

Every algorithm is a :class:`Trainer`. Those that learn from games they play
derive from :class:`GameLearner`, which owns a
:class:`~tabletop_rl.rollout.collector.MultiSeatCollector` and implements the
*learner interface* (``begin_collect`` / ``policy_fn`` / ``emit`` /
``end_collect``). The population league drives the same interface from its
own collector, so any game-playing algorithm can share tables with others.

Checkpoints are one ``torch.save`` dict::

    {"manifest": {...}, "policies": [policy, ...], "trainer_state": {...}}

Each policy is self-describing (``kind: neural`` with a model config, spec and
weights, or ``kind: table``), so ``ckpt:`` agent specs load any algorithm's
policies without knowing the algorithm.
"""

from __future__ import annotations

import copy
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

import tabletop_rl
from tabletop_rl.agents.base import Agent
from tabletop_rl.core.game import Game, GameSpec, require
from tabletop_rl.nn.base import ModelSpec, PolicyNet
from tabletop_rl.nn.registry import build_model
from tabletop_rl.opponents.provider import OpponentProvider, SelfPlay
from tabletop_rl.rollout.collector import MultiSeatCollector, PolicyContext, SeatTransition


@dataclass
class CheckpointManifest:
    algo_name: str
    game_id: str
    spec_hash: str
    spec: dict[str, Any]
    total_steps: int
    hparams: dict[str, Any] = field(default_factory=dict)
    game_config: Any = None  # the experiment's ``game:`` block, so tools can rebuild the game
    library_version: str = tabletop_rl.__version__
    format_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def neural_policy(name: str, model: PolicyNet, temperature: float = 0.0) -> dict[str, Any]:
    return {
        "name": name,
        "kind": "neural",
        "model_cfg": dict(model.model_cfg),
        "model_spec": model.spec.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "temperature": float(temperature),
    }


def table_policy(name: str, table: dict[str, np.ndarray], temperature: float = 1.0) -> dict[str, Any]:
    return {"name": name, "kind": "table", "table": {k: np.asarray(v, dtype=np.float64) for k, v in table.items()},
            "temperature": float(temperature)}


POLICY_LOADERS: dict[str, Callable[..., Agent]] = {}


def register_policy_kind(kind: str):
    """Register a loader ``fn(entry, temperature, device) -> Agent`` for a checkpoint policy kind."""

    def deco(fn):
        POLICY_LOADERS[kind] = fn
        return fn

    return deco


@register_policy_kind("neural")
def _load_neural(entry: dict[str, Any], temperature: float, device: str) -> Agent:
    from tabletop_rl.agents.simple import NeuralAgent

    model = build_model(dict(entry["model_cfg"]), ModelSpec.from_dict(entry["model_spec"]))
    model.load_state_dict(entry["state_dict"])
    model.eval()
    return NeuralAgent(model, temperature=temperature, device=device, name=entry["name"])


@register_policy_kind("table")
def _load_table(entry: dict[str, Any], temperature: float, device: str) -> Agent:
    from tabletop_rl.agents.simple import TablePolicyAgent

    return TablePolicyAgent(entry["table"], temperature=temperature, name=entry["name"],
                            key=entry.get("key", "infostate"), values_are_q=entry.get("values_are_q", False))


def agent_from_policy(entry: dict[str, Any], temperature: Optional[float] = None, device: str = "cpu") -> Agent:
    """Build the agent that plays one saved policy entry."""
    import tabletop_rl.algos  # noqa: F401  (registers every policy kind)

    t = entry.get("temperature", 0.0) if temperature is None else temperature
    try:
        loader = POLICY_LOADERS[entry["kind"]]
    except KeyError:
        raise ValueError(f"Unknown policy kind {entry['kind']!r}") from None
    return loader(entry, t, device)


class Trainer(ABC):
    """Base of every algorithm."""

    algo_name: str = "base"
    plays_to_learn: bool = True  # learns from the games it plays (False: tree search on its own simulations)
    eval_temperature: float = 0.0  # how its policies play in evaluation and as snapshots
    required_capabilities: tuple[str, ...] = ()

    def __init__(self, make_game: Callable[[], Game], seed: Optional[int] = None, device: str = "auto",
                 max_total_steps: int = 100_000, game_id: str = "custom", amp: Any = "auto") -> None:
        self.make_game = make_game
        probe = make_game()
        require(probe, *self.required_capabilities, by=self.algo_name)
        self.spec: GameSpec = probe.spec
        self.num_players = self.spec.num_players
        self.num_actions = self.spec.num_actions
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        from tabletop_rl.nn.accel import Precision, resolve_device

        self.device = resolve_device(device)
        self.precision = Precision(self.device, amp)  # fp16 autocast + loss scaling on CUDA
        self.max_total_steps = int(max_total_steps)
        self.game_id = game_id
        self.total_steps = 0

    # ------------------------------------------------------------ to implement

    @abstractmethod
    def train_step(self) -> dict[str, float]:
        """One collect-and-update cycle. Advances ``total_steps``."""

    @abstractmethod
    def policies(self) -> list[dict[str, Any]]:
        """The playable policies (see :func:`neural_policy`, :func:`table_policy`)."""

    def trainer_state(self) -> dict[str, Any]:
        """Everything else needed to resume (optimizers, buffers, RNG...)."""
        return {}

    def load_trainer_state(self, state: dict[str, Any], policies: list[dict[str, Any]]) -> None:
        """Restore from :meth:`trainer_state` and the saved policies."""

    def hparams(self) -> dict[str, Any]:
        return {}

    # ------------------------------------------------------------ opponents

    def set_opponents(self, provider: OpponentProvider) -> None:
        """Choose who plays the seats the learner does not (default: self-play)."""

    # ------------------------------------------------------------ agents

    def close(self) -> None:
        """Release worker processes and the like (no-op unless the trainer starts any)."""

    def eval_agents(self, temperature: Optional[float] = None) -> list[Agent]:
        t = self.eval_temperature if temperature is None else temperature
        return [agent_from_policy(p, temperature=t, device="cpu") for p in self.policies()]

    def snapshot_agents(self, temperature: Optional[float] = None) -> list[Agent]:
        """Frozen copies of the current policies (they do not change as training goes on)."""
        return self.eval_agents(temperature)

    def policy_names(self) -> list[str]:
        return [p["name"] for p in self.policies()]

    # ------------------------------------------------------------ checkpoints

    def manifest(self) -> CheckpointManifest:
        return CheckpointManifest(
            algo_name=self.algo_name, game_id=self.game_id, spec_hash=self.spec.spec_hash(),
            spec=self.spec.describe(), total_steps=int(self.total_steps), hparams=self.hparams(),
            game_config=getattr(self, "game_config", None),
        )

    def save_checkpoint(self, path: str) -> CheckpointManifest:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        m = self.manifest()
        torch.save({"manifest": m.to_dict(), "policies": self.policies(), "trainer_state": self.trainer_state()},
                   path)
        return m

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        m = ckpt["manifest"]
        if m.get("algo_name") != self.algo_name:
            raise ValueError(f"Checkpoint was written by {m.get('algo_name')!r}, not {self.algo_name!r}")
        if m.get("spec_hash") != self.spec.spec_hash():
            raise ValueError(
                f"Checkpoint is for game spec {m.get('spec_hash')} ({m.get('spec', {}).get('name')}), "
                f"but this game is {self.spec.spec_hash()}: action and observation layouts differ."
            )
        self.total_steps = int(m.get("total_steps", 0))
        self.load_trainer_state(ckpt.get("trainer_state", {}), ckpt["policies"])


def build_models(spec: GameSpec, model_cfg: Optional[dict[str, Any]], n: int,
                 seat_model_cfgs: Optional[Sequence[dict[str, Any]]] = None,
                 default: Optional[dict[str, Any]] = None) -> list[PolicyNet]:
    """``n`` independently initialised networks; ``seat_model_cfgs[i]`` is merged over the base config."""
    if model_cfg and default and "name" in default:
        base = dict(model_cfg)  # a default naming another architecture does not mix with the user's config
    else:
        base = {**(default or {}), **(model_cfg or {})}
    out = []
    for i in range(n):
        cfg = copy.deepcopy(base)
        if seat_model_cfgs:
            cfg.update(copy.deepcopy(seat_model_cfgs[i % len(seat_model_cfgs)]))
        out.append(build_model(cfg, spec))
    return out


def load_policy_weights(models: Sequence[PolicyNet], policies: list[dict[str, Any]]) -> None:
    neural = [p for p in policies if "state_dict" in p]  # neural and neural-backed kinds (boltzmann, ...)
    if len(neural) != len(models):
        raise ValueError(f"Checkpoint holds {len(neural)} networks, this trainer has {len(models)}; "
                         "shared_policy and the number of players must match.")
    for m, p in zip(models, neural):
        m.load_state_dict(p["state_dict"])


class _AllSeats:
    """A seat-batched policy_fn, marked for the collector (``all_seats``)."""

    all_seats = True

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn

    def __call__(self, *args: Any) -> Any:
        return self.fn(*args)


def seat_array(seat: Any, n: int) -> np.ndarray:
    """``seat`` as one seat per env index (it is an int, or already an array)."""
    return np.full(n, seat, dtype=np.int64) if np.ndim(seat) == 0 else np.asarray(seat, dtype=np.int64)


class GameLearner(Trainer):
    """A trainer that learns from the games it plays, through a multi-seat collector.

    ``shared_policy=True``: one learner plays every seat it holds. ``False``: one
    learner per seat (``learner_of(seat) == seat``), each with its own network.
    """

    uses_live_games: bool = True  # policy_fn reads ctx.game(env) (search, infostate keys, privileged critic)
    seat_batched: bool = False  # policy_fn also takes an int array of seats (one batch for every seat)

    def __init__(self, make_game: Callable[[], Game], shared_policy: bool = True, num_envs: int = 16,
                 rollout_steps: int = 32, opponents: Optional[OpponentProvider] = None,
                 reward_scale: float = 1.0, shaping_weight: float = 0.0, **kw: Any) -> None:
        super().__init__(make_game, **kw)
        self.shared_policy = bool(shared_policy)
        self.num_learners = 1 if self.shared_policy else self.num_players
        self.num_envs = int(num_envs)
        self.rollout_steps = int(rollout_steps)
        self.reward_scale = float(reward_scale)
        self.shaping_weight = float(shaping_weight)
        self.opponents = (opponents or SelfPlay()).bind(self.num_players)
        self._ready = False  # subclasses call finish_init() once their own state exists
        self.collector = MultiSeatCollector(
            make_game, self.num_envs, lineup_fn=self.opponents, seed=self.seed,
            on_episode_start=self._episode_start_hook, on_episode_end=self._episode_end_hook,
        )

    def finish_init(self) -> None:
        """Call at the end of a subclass ``__init__``."""
        self._ready = True
        self.bind_envs(self.num_envs)

    def learner_of(self, seat: int) -> int:
        return 0 if self.shared_policy else seat

    def set_opponents(self, provider: OpponentProvider) -> None:
        self.opponents = provider.bind(self.num_players)
        self.collector.set_lineup(self.opponents)
        self.collector.restart_all()
        self.bind_envs(self.num_envs)

    def _episode_start_hook(self, env: int, controllers: list[Any]) -> None:
        if not self._ready:
            return
        self.on_episode_start(env, [s for s, c in enumerate(controllers) if isinstance(c, (int, np.integer))])

    def _episode_end_hook(self, env: int, controllers: list[Any], returns: np.ndarray, length: int) -> None:
        self.opponents.on_result(controllers, returns)

    # ------------------------------------------------------------ learner interface

    def bind_envs(self, num_envs: int) -> None:
        """Reset per-game state for a collector of ``num_envs`` games."""

    def on_episode_start(self, env: int, learner_seats: list[int]) -> None:
        """A new game started in ``env``."""

    def begin_collect(self) -> None:
        pass

    @abstractmethod
    def policy_fn(self, seat: int, idxs: list[int], obs: list[Any], masks: np.ndarray,
                  ctx: PolicyContext) -> tuple[np.ndarray, Optional[Sequence[Any]]]:
        ...

    @abstractmethod
    def emit(self, t: SeatTransition) -> None:
        ...

    def end_collect(self) -> dict[str, float]:
        return {"steps": float(self.total_steps)}

    def train_step(self) -> dict[str, float]:
        self.begin_collect()
        before = self.collector.total_steps
        self.collector.collect(self.rollout_steps, self.collect_policy(), self.emit)
        self.total_steps += self.collector.total_steps - before
        metrics = self.end_collect()
        metrics.update(self.return_metrics())
        return metrics

    def collect_policy(self) -> Any:
        """The policy the collector calls: with a shared policy and a seat-batched
        ``policy_fn``, one call per step covers every seat this learner holds."""
        if self.seat_batched and self.shared_policy:
            return _AllSeats(self.policy_fn)
        return self.policy_fn

    def return_metrics(self) -> dict[str, float]:
        out = {}
        for p in range(self.num_players):
            r = self.collector.mean_recent_return(p)
            if r is not None:
                out[f"p{p}_return"] = r
        return out

    @property
    def recent_actions(self) -> list[list[int]]:
        return self.collector.recent_actions

    def reward(self, t: SeatTransition, gamma: float = 1.0) -> float:
        from tabletop_rl.rollout.shaping import shaped_reward

        return shaped_reward(t, gamma, self.shaping_weight, self.reward_scale)
