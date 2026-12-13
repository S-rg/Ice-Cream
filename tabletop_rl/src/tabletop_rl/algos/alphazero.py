"""AlphaZero: an actor-critic trained on its own tree search.

Every decision a learner seat makes in a training game is chosen by MCTS with
the current network as evaluator. The search's improved policy becomes the
actor's target (cross-entropy) and the game's final returns the critic's
target (mean squared error). Hidden-information games are searched with
information-set MCTS over ``determinize`` samples.

The network is any :class:`~tabletop_rl.nn.actor_critic.ActorCritic`
configuration. The default critic is a ``value_vector`` head (one value per
player, which n-player search needs); a scalar ``value`` head also works for
two-player zero-sum games. The search is configurable too: ``simulations``,
``selection`` (``puct``, ``uct``, ``gumbel``), root Dirichlet noise. As with
every game-playing trainer, opponents can be the learner itself (self-play,
default), fixed agents or a snapshot league.

Searched moves are batched: the leaves of every game waiting on the learner
are evaluated in one forward pass.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from tabletop_rl.algos.base import GameLearner, build_models, load_policy_weights, neural_policy
from tabletop_rl.algos.onpolicy import make_optimizer
from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.core.game import relative_returns, require
from tabletop_rl.core.spaces import collate
from tabletop_rl.search.evaluators import NetworkEvaluator
from tabletop_rl.search.mcts import MCTS, run_searches


@register_trainer("alphazero")
class AlphaZeroTrainer(GameLearner):
    algo_name = "alphazero"
    eval_temperature = 0.0
    required_capabilities = ("clone",)

    def __init__(
        self,
        make_game,
        model: Optional[dict[str, Any]] = None,
        num_envs: int = 16,
        rollout_steps: int = 16,
        simulations: int = 50,
        selection: Any = "puct",
        c_puct: float = 1.5,
        dirichlet_alpha: Optional[float] = 0.3,
        dirichlet_frac: float = 0.25,
        temperature_moves: int = 8,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        optimizer_type: str = "adam",
        batch_size: int = 256,
        replay_size: int = 50_000,
        min_replay: int = 512,
        updates_per_step: int = 4,
        c_v: float = 1.0,
        max_grad_norm: float = 5.0,
        **kw: Any,
    ) -> None:
        kw.pop("shared_policy", None)
        super().__init__(make_game, shared_policy=True, num_envs=num_envs, rollout_steps=rollout_steps, **kw)
        self.hidden = not self.spec.perfect_information
        if self.hidden:
            require(make_game(), "determinize", by="alphazero on a hidden-information game")
        default = {"critic": {"encoder": "shared", "heads": [{"type": "value_vector"}]}}
        self.model_cfg = dict(model or {})
        self.model = build_models(self.spec, self.model_cfg, 1, None, default)[0].to(self.device)
        if self.model.recurrent:
            raise ValueError("alphazero needs a feed-forward network (memory: none)")
        self.optimizer = make_optimizer(optimizer_type, self.model.parameters(), lr, weight_decay)
        self.simulations = int(simulations)
        if isinstance(selection, str) and selection == "puct":
            selection = {"type": "puct", "c_puct": c_puct}
        self.selection = selection
        self.dirichlet_alpha, self.dirichlet_frac = dirichlet_alpha, dirichlet_frac
        self.temperature_moves = int(temperature_moves)
        self.batch_size, self.min_replay = int(batch_size), int(min_replay)
        self.updates_per_step, self.c_v, self.max_grad_norm = int(updates_per_step), float(c_v), float(max_grad_norm)
        self.replay: deque = deque(maxlen=int(replay_size))
        self.evaluator = NetworkEvaluator(self.model, device=str(self.device))
        self._records: dict[tuple[int, int], list[tuple[Any, np.ndarray, np.ndarray]]] = {}
        self._moves: dict[int, int] = {}
        self.finish_init()

    def _mcts(self) -> MCTS:
        return MCTS(self.evaluator, self.simulations, self.selection, self.dirichlet_alpha, self.dirichlet_frac,
                    determinize=self.hidden, seed=int(self.rng.integers(0, 2**31 - 1)))

    # ------------------------------------------------------------ learner interface

    def bind_envs(self, num_envs: int) -> None:
        self._records = {}
        self._moves = {}

    def on_episode_start(self, env: int, learner_seats: list[int]) -> None:
        self._moves[env] = 0
        for s in range(self.num_players):
            self._records.pop((env, s), None)

    def policy_fn(self, seat, idxs, obs, masks, ctx):
        mcts = self._mcts()
        results = run_searches([mcts.search_gen(ctx.game(i), seat) for i in idxs], self.evaluator)
        acts = np.zeros(len(idxs), dtype=np.int64)
        metas = []
        for j, (i, res) in enumerate(zip(idxs, results)):
            moves = self._moves.get(i, 0)
            self._moves[i] = moves + 1
            if moves < self.temperature_moves:
                p = np.where(masks[j], res.visits, 0.0)
                acts[j] = int(self.rng.choice(len(p), p=p / p.sum())) if p.sum() > 0 else int(res.action)
            else:
                acts[j] = int(res.action)
            metas.append(res.policy.astype(np.float32))
        return acts, metas

    def emit(self, t) -> None:
        key = (t.env, t.seat)
        self._records.setdefault(key, []).append((t.obs, t.mask, t.meta))
        if t.done:
            rets = t.returns if t.returns is not None else np.eye(self.num_players)[t.seat] * t.reward
            target = relative_returns(np.asarray(rets, dtype=np.float32) * self.reward_scale, t.seat)
            for obs, mask, pi in self._records.pop(key):
                self.replay.append((obs, mask, pi, target))

    def end_collect(self) -> dict[str, float]:
        metrics: dict[str, float] = {"steps": float(self.total_steps), "replay": float(len(self.replay))}
        if len(self.replay) < self.min_replay:
            return metrics
        self.model.train()
        tot_p = tot_v = 0.0
        for _ in range(self.updates_per_step):
            idx = self.rng.integers(0, len(self.replay), size=min(self.batch_size, len(self.replay)))
            batch = [self.replay[i] for i in idx]
            obs = collate(self.spec.obs_space, [b[0] for b in batch], self.device)
            masks = torch.as_tensor(np.stack([b[1] for b in batch]), dtype=torch.bool, device=self.device)
            pi = torch.as_tensor(np.stack([b[2] for b in batch]), device=self.device)
            z = torch.as_tensor(np.stack([b[3] for b in batch]), device=self.device)
            out = self.model(obs, None, masks)
            logp = F.log_softmax(out.logits, -1).masked_fill(~masks, 0.0)
            p_loss = -(pi * logp).sum(-1).mean()
            v_loss = F.mse_loss(out.values, z) if out.values is not None else F.mse_loss(out.value, z[:, 0])
            loss = p_loss + self.c_v * v_loss
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            tot_p += float(p_loss.detach())
            tot_v += float(v_loss.detach())
        metrics.update({"policy_loss": tot_p / self.updates_per_step, "value_loss": tot_v / self.updates_per_step})
        return metrics

    # ------------------------------------------------------------ agents & checkpoints

    def search_agent(self, simulations: Optional[int] = None):
        """The trained network inside MCTS (no exploration noise)."""
        from tabletop_rl.agents.search import MCTSAgent

        return MCTSAgent(net=self.eval_agents()[0], simulations=simulations or self.simulations,
                         selection=self.selection, name="alphazero+mcts")

    def policies(self):
        return [neural_policy("policy", self.model, self.eval_temperature)]

    def trainer_state(self):
        return {"optimizer": self.optimizer.state_dict()}

    def load_trainer_state(self, state, policies):
        load_policy_weights([self.model], policies)
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])

    def hparams(self):
        return {"simulations": self.simulations, "selection": self.selection,
                "temperature_moves": self.temperature_moves}
