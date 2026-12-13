"""Built-in agents: random, first-legal, neural policies, policy tables, LLM and remote."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch

from tabletop_rl.agents.base import Agent, AgentCaps, BatchedAgent, DecisionContext, masked_softmax, sample_from_logits
from tabletop_rl.agents.registry import register_agent
from tabletop_rl.core.spaces import collate


@register_agent("random")
class RandomAgent(BatchedAgent):
    caps = AgentCaps(batched=True)

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.name = "random"

    def act(self, obs, mask, ctx):
        return int(self.rng.choice(np.flatnonzero(mask)))

    def act_batch(self, obs, masks, players):
        return np.asarray([self.rng.choice(np.flatnonzero(m)) for m in masks], dtype=np.int64)

    def action_probs(self, obs, mask, ctx):
        return mask / mask.sum()


@register_agent("first_legal")
class FirstLegalAgent(Agent):
    caps = AgentCaps(stochastic=False)

    def act(self, obs, mask, ctx):
        return int(np.flatnonzero(mask)[0])

    def action_probs(self, obs, mask, ctx):
        p = np.zeros(len(mask))
        p[np.flatnonzero(mask)[0]] = 1.0
        return p


@register_agent("neural")
class NeuralAgent(BatchedAgent):
    """Plays a :class:`~tabletop_rl.nn.base.PolicyNet`. Keeps recurrent memory across its own
    decisions within a game. ``temperature=0`` plays the most likely legal action."""

    def __init__(self, model: Any, temperature: float = 0.0, device: str = "cpu", name: str = "neural") -> None:
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.temperature = float(temperature)
        self.name = name
        self.state: Optional[torch.Tensor] = None
        self.caps = AgentCaps(stateful=self.model.recurrent, stochastic=self.temperature > 0,
                              batched=not self.model.recurrent)

    def reset(self, player, spec, seed):
        super().reset(player, spec, seed)
        self.state = self.model.initial_state(1, self.device)

    def _logits(self, obs, mask: np.ndarray, keep_state: bool) -> np.ndarray:
        space = self.model.spec.obs_space
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            out = self.model(collate(space, [obs], self.device), self.state,
                             torch.as_tensor(mask[None], device=self.device))
        if was_training:
            self.model.train()
        if keep_state:
            self.state = out.state
        return out.logits[0].float().cpu().numpy()

    def act(self, obs, mask, ctx):
        rng = getattr(self, "rng", None) or ctx.rng
        return sample_from_logits(self._logits(obs, mask, True), mask, self.temperature, rng)

    def action_probs(self, obs, mask, ctx):
        # Feed-forward exact; recurrent networks are queried with their current memory, unchanged.
        return masked_softmax(self._logits(obs, mask, False), mask, max(self.temperature, 1e-8) if self.temperature > 0 else 0)

    def act_batch(self, obs, masks, players):
        if self.model.recurrent:
            raise RuntimeError("act_batch needs a feed-forward model")
        space = self.model.spec.obs_space
        with torch.no_grad():
            out = self.model(collate(space, obs, self.device), None, torch.as_tensor(masks, device=self.device))
        logits = out.logits.float().cpu().numpy()
        rng = getattr(self, "rng", None) or np.random.default_rng()
        return np.asarray([sample_from_logits(l, m, self.temperature, rng) for l, m in zip(logits, masks)])

    def copy(self) -> "NeuralAgent":
        a = NeuralAgent.__new__(NeuralAgent)
        a.__dict__.update(self.__dict__)
        a.state = None
        return a


@register_agent("table")
class TablePolicyAgent(Agent):
    """Plays a table ``{state key: probabilities}`` (CFR average policies) or ``{state key: Q-values}``
    (``values_are_q=True``: plays the best legal action).

    Keys are the game's ``infostate_key`` (``key="infostate"``, the default) or a hash of the
    observation (``key="observation"``, see :func:`tabletop_rl.algos.tabular_q.obs_key`). Unknown
    states fall back to uniform.
    """

    caps = AgentCaps(needs_game=True)

    def __init__(self, table: Mapping[str, np.ndarray], temperature: float = 1.0, greedy: bool = False,
                 name: str = "table", key: str = "infostate", values_are_q: bool = False) -> None:
        self.table = table
        self.temperature = temperature
        self.values_are_q = values_are_q
        self.greedy = greedy or temperature <= 0 or values_are_q
        self.key = key
        self.name = name

    def _key(self, obs, ctx) -> str:
        if self.key == "observation":
            from tabletop_rl.algos.tabular_q import obs_key

            return obs_key(ctx.spec.obs_space, obs)
        return ctx.game.infostate_key(ctx.player)

    def action_probs(self, obs, mask, ctx):
        p = self.table.get(self._key(obs, ctx))
        legal = mask.astype(np.float64)
        if p is None:
            return legal / legal.sum()
        p = np.asarray(p, dtype=np.float64)
        if self.greedy:
            score = np.where(mask, p, -np.inf)
            best = np.flatnonzero(score == score.max())
            q = np.zeros_like(p)
            q[best] = 1.0 / len(best)
            return q
        p = p * legal
        if p.sum() <= 0:
            return legal / legal.sum()
        return p / p.sum()

    def act(self, obs, mask, ctx):
        p = self.action_probs(obs, mask, ctx)
        return int(ctx.rng.choice(len(p), p=p))


@register_agent("llm")
class LLMAgent(Agent):
    """Asks a text model. ``complete`` is a callable ``prompt -> reply``; the first integer in the
    reply that is a legal action is played, otherwise a random legal action. Needs the game's
    ``observation_text``."""

    caps = AgentCaps(needs_game=True)

    def __init__(self, complete: Optional[Callable[[str], str]] = None, name: str = "llm") -> None:
        self.complete = complete
        self.name = name

    def act(self, obs, mask, ctx):
        legal = np.flatnonzero(mask)
        if self.complete is not None:
            text = ctx.game.observation_text(ctx.player)
            prompt = f"{text}\nLegal actions: {legal.tolist()}\nReply with one action number."
            import re

            for tok in re.findall(r"-?\d+", str(self.complete(prompt))):
                if int(tok) in legal:
                    return int(tok)
        return int(ctx.rng.choice(legal))


@register_agent("remote")
class RemoteAgent(Agent):
    """Calls ``endpoint(obs, mask, player) -> action``; illegal answers or errors fall back to
    the first legal action."""

    def __init__(self, endpoint: Optional[Callable[..., int]] = None, name: str = "remote") -> None:
        self.endpoint = endpoint
        self.name = name

    def act(self, obs, mask, ctx):
        legal = np.flatnonzero(mask)
        if self.endpoint is not None:
            try:
                a = int(self.endpoint(obs, mask, ctx.player))
                if mask[a]:
                    return a
            except Exception:
                pass
        return int(legal[0])
