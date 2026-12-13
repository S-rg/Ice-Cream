"""Search agents: MCTS on top of any network, or with random rollouts.

``mcts:simulations=200,net=runs/x/final.pt`` searches with a trained actor-critic
(PPO, MAPPO, AlphaZero...): the actor's policy as priors, the critic's value at
the leaves. Without ``net`` it uses random rollouts. On hidden-information
games it searches over determinizations (``mode: ismcts`` or ``pimc``) and never
reads hidden state directly.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from tabletop_rl.agents.base import Agent, AgentCaps
from tabletop_rl.agents.registry import register_agent


@register_agent("mcts")
class MCTSAgent(Agent):
    caps = AgentCaps(needs_game=True)

    def __init__(
        self,
        net: Any = None,
        simulations: int = 100,
        selection: str | dict = "puct",
        c_puct: float = 1.5,
        mode: str = "auto",  # auto | perfect | ismcts | pimc
        worlds: int = 8,
        temperature: float = 0.0,
        rollouts: int = 1,
        policy: Optional[str] = None,
        device: str = "cpu",
        name: Optional[str] = None,
    ) -> None:
        from tabletop_rl.search import MCTS, NetworkEvaluator, RolloutEvaluator

        model = None
        if isinstance(net, str):
            from tabletop_rl.experiments.store import load_agent

            path = net.split(":", 1)[1] if net.startswith("ckpt:") else net
            if policy and "#" not in path:
                path = f"{path}#{policy}"
            model = load_agent(path, device=device).model
        elif net is not None:
            model = getattr(net, "model", net)
        evaluator = NetworkEvaluator(model, device=device) if model is not None else RolloutEvaluator(rollouts=rollouts)
        if isinstance(selection, str) and selection == "puct":
            selection = {"type": "puct", "c_puct": c_puct}
        self.mcts = MCTS(evaluator, simulations=simulations, selection=selection)
        self.mode = mode
        self.worlds = worlds
        self.temperature = temperature
        self.name = name or (f"mcts{simulations}" + ("+net" if model is not None else ""))

    def reset(self, player, spec, seed):
        super().reset(player, spec, seed)
        self.mcts.rng = np.random.default_rng(seed)
        mode = self.mode
        if mode == "auto":
            mode = "perfect" if spec.perfect_information else "ismcts"
        self._mode = mode

    def _search(self, game):
        from tabletop_rl.search import pimc_search

        if self._mode == "pimc":
            return pimc_search(self.mcts, game, self.player, self.worlds)
        self.mcts.determinize = self._mode == "ismcts"
        return self.mcts.search(game, self.player)

    def act(self, obs, mask, ctx):
        res = self._search(ctx.game)
        if self.temperature <= 0:
            return int(res.action) if mask[res.action] else int(np.argmax(np.where(mask, res.visits, -1)))
        p = np.where(mask, res.visits, 0.0) ** (1.0 / self.temperature)
        return int(self.rng.choice(len(p), p=p / p.sum()))

    def action_probs(self, obs, mask, ctx):
        res = self._search(ctx.game)
        p = np.where(mask, res.policy, 0.0)
        return p / p.sum() if p.sum() > 0 else mask / mask.sum()
