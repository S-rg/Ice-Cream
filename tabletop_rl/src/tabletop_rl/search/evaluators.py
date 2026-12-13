"""Leaf evaluators for tree search: what a new state is worth, and which moves look promising.

An evaluator maps a batch of game states to ``(priors, values)``: ``priors[i]`` is
a probability vector over actions for the player to move (zero on illegal
actions), ``values[i]`` the expected return of every player, absolute order.

- :class:`NetworkEvaluator`: any actor-critic network (PPO, MAPPO, AlphaZero...). The
  actor gives the priors; the critic gives the values (a ``value_vector`` head
  directly; a scalar ``value`` head is spread zero-sum over the other players).
- :class:`RolloutEvaluator`: uniform priors and the result of playing the game out with
  an agent (random by default).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import torch

from tabletop_rl.agents.base import Agent, DecisionContext
from tabletop_rl.core.game import CHANCE, Game, absolute_returns, resolve_chance
from tabletop_rl.core.spaces import collate


class Evaluator:
    def evaluate(self, games: Sequence[Game]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        raise NotImplementedError


class NetworkEvaluator(Evaluator):
    def __init__(self, model: Any, device: str = "cpu", temperature: float = 1.0, precision: Any = None) -> None:
        self.model = model
        self.device = torch.device(device)
        self.temperature = temperature
        self.precision = precision  # nn.accel.Precision: fp16 inference on CUDA
        if model.recurrent:
            raise ValueError("tree search needs a feed-forward network (recurrent memory has no meaning off the "
                             "played path)")

    def evaluate(self, games):
        players = [g.current_player() for g in games]
        obs = [g.observation(p) for g, p in zip(games, players)]
        masks = np.stack([g.legal_mask() for g in games])
        priv = None
        if any(getattr(self.model, "critic_privileged", [])):
            priv = torch.as_tensor(np.stack([g.state_observation() for g in games]), dtype=torch.float32,
                                   device=self.device)
        if self.model.training:  # switching modes walks every module: only when needed
            self.model.eval()
        ctx = self.precision.infer() if self.precision is not None else torch.no_grad()
        with ctx:
            out = self.model(collate(self.model.spec.obs_space, obs, self.device), None,
                             torch.as_tensor(masks, device=self.device), priv)
            logits = out.logits.float() / max(self.temperature, 1e-6)
            priors_t = torch.softmax(logits, -1)
            vals_t = out.values if out.values is not None else out.value
            if vals_t is None:
                raise ValueError("NetworkEvaluator needs a network with a critic")
            vals_t = vals_t.float()
            # One device-to-host copy per batch.
            packed = torch.cat([priors_t, vals_t.reshape(len(games), -1)], dim=1).cpu().numpy()
        priors = packed[:, :priors_t.shape[1]]
        n = games[0].spec.num_players
        tail = packed[:, priors_t.shape[1]:]
        if out.values is not None:
            values = [absolute_returns(tail[i], players[i]) for i in range(len(games))]
        else:
            v = tail[:, 0]
            values = []
            for i, p in enumerate(players):
                vec = np.full(n, -v[i] / max(1, n - 1), dtype=np.float32)
                vec[p] = v[i]
                values.append(vec)
        return [pr * m for pr, m in zip(priors, masks)], values


class RolloutEvaluator(Evaluator):
    def __init__(self, agent: Optional[Agent] = None, rollouts: int = 1, seed: Optional[int] = None) -> None:
        from tabletop_rl.agents.simple import RandomAgent

        self.agent = agent or RandomAgent(seed)
        self.rollouts = int(rollouts)
        self.rng = np.random.default_rng(seed)

    def _playout(self, game: Game) -> np.ndarray:
        g = game.clone()
        agents = {}
        while not g.is_terminal():
            p = g.current_player()
            if p == CHANCE:
                resolve_chance(g, self.rng)
                continue
            a = agents.get(p)
            if a is None:
                a = agents[p] = self.agent.copy()
                a.reset(p, g.spec, int(self.rng.integers(0, 2**31 - 1)))
            mask = g.legal_mask()
            g.step(int(a.act(g.observation(p), mask, DecisionContext(p, g.spec, self.rng,
                                                                       g if a.caps.needs_game else None))))
        return np.asarray(g.returns(), dtype=np.float32)

    def evaluate(self, games):
        priors, values = [], []
        for g in games:
            m = g.legal_mask().astype(np.float64)
            priors.append(m / m.sum())
            values.append(np.mean([self._playout(g) for _ in range(self.rollouts)], axis=0))
        return priors, values
