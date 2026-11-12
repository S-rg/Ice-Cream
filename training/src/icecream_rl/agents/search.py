"""Determinized search agents (Monte Carlo and ISMCTS) using Determinizer."""

from __future__ import annotations

import numpy as np

from icecream import ActionLayout, Game, HeuristicPlayer, InfoSet, RandomPlayer, RuleConfig
from icecream_rl.agents.base import Agent, AgentCaps, DecisionContext
from icecream_rl.agents.registry import register_agent


@register_agent("determinized_mc")
@register_agent("ismcts")
class DeterminizedMCAgent(Agent):
    """Monte Carlo planning agent over determinized consistent worlds."""

    caps = AgentCaps(
        obs_view="raw",
        stateful=False,
        stochastic=True,
        needs_simulator=True,
        time_budget_ms=100,
    )

    def __init__(self, n_worlds: int = 8, rollout_depth: int = 15) -> None:
        self.n_worlds = n_worlds
        self.rollout_depth = rollout_depth

    def act(self, obs: InfoSet, mask: np.ndarray, ctx: DecisionContext) -> int:
        legal_actions = np.flatnonzero(mask)
        if len(legal_actions) == 1:
            return int(legal_actions[0])

        if ctx.determinizer is None:
            # Fallback if no determinizer provided
            return int(self.rng.choice(legal_actions))

        # Sample consistent worlds
        worlds: list[Game] = ctx.determinizer.sample(self.n_worlds, rng=self.rng)

        action_scores = np.zeros(len(legal_actions), dtype=np.float32)

        # One rollout bot per seat, reset with the real rules so its action
        # layout and seat match the game (the defaults are 2-player, seat 0).
        sim_bots = []
        for s in range(self.rules.num_players):
            bot = HeuristicPlayer()
            bot.reset(s, self.rules, int(self.rng.integers(0, 2**31 - 1)))
            sim_bots.append(bot)

        for a_idx, act in enumerate(legal_actions):
            payoff_sum = 0.0
            for g in worlds:
                sim_game = g.copy()
                try:
                    sim_game.step(act)
                except Exception:
                    continue

                # Rollout until termination or depth limit
                depth = 0
                while not sim_game.is_terminal and depth < self.rollout_depth:
                    sim_curr = sim_game.current_player
                    sim_mask = sim_game.legal_mask()
                    sim_info = sim_game.infoset(sim_curr)
                    sim_act = sim_bots[sim_curr].act(sim_info, sim_mask)
                    sim_game.step(sim_act)
                    depth += 1

                # Evaluate outcome: opponent score - my score (higher is better)
                scores = sim_game.returns()
                my_score = scores[self.seat]
                opp_score = np.mean(
                    [scores[o] for o in range(self.rules.num_players) if o != self.seat]
                )
                payoff_sum += float(opp_score - my_score)

            action_scores[a_idx] = payoff_sum / max(1, len(worlds))

        best_idx = int(np.argmax(action_scores))
        return int(legal_actions[best_idx])
