"""Counterfactual Regret Minimization: vanilla CFR, CFR+ and Discounted CFR.

Adapted from RLCard's ``rlcard/agents/cfr_agent.py``
(https://github.com/datamllab/rlcard), distributed under the MIT license:

    Copyright (c) 2019 DATA Lab at Texas A&M University

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Kept from RLCard: one iteration traverses the tree once per player; every legal
action is explored at every decision node; regrets weighted by the other
players' (and chance's) reach probability; the average policy of ``cfr``
accumulated with weight ``iteration * own reach * action probability``; regret
matching (uniform when no positive regret).

Changed: branches are explored on ``Game.clone()`` instead of
``env.step()``/``env.step_back()``; information sets are keyed by the game's
``infostate_key``; with explicit chance nodes, chance outcomes are enumerated
and weighted by their probability (exact CFR; RLCard samples one deal per
traversal, which is still what happens for games that deal at ``reset``, or
with ``chance: sample``); unseen information sets are uniform over legal actions
without writing into the current policy; the current policy is recomputed
after each player's pass (alternating updates, as in OpenSpiel's ``CFRSolver``)
rather than after the full iteration, which on Kuhn poker reaches a given
exploitability about ten times sooner; added CFR+ (regrets floored at zero,
linear averaging, alternating updates) and Discounted CFR (Brown & Sandholm's
alpha/beta/gamma discounting, defaults 1.5/0/2); a budget on engine steps stops
runaway traversals; tables are saved in this library's checkpoint format.

Full-width CFR visits every legal action at every node, so the work grows
exponentially with game length: it is for small games (Kuhn, Leduc, small
custom games). ``max_nodes_per_traversal`` turns an infeasible game into a clear
error instead of a run that never finishes.

References: Zinkevich et al., "Regret Minimization in Games with Incomplete
Information", NeurIPS 2007; Lanctot et al., "Monte Carlo Sampling for Regret
Minimization in Extensive Games", NeurIPS 2009; Tammelin, "Solving Large
Imperfect Information Games Using CFR+", 2014; Brown & Sandholm, "Solving
Imperfect-Information Games via Discounted Regret Minimization", AAAI 2019.
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np

from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.algos.tree_base import ITERATION_DONE, TraversalBudgetExceeded, TreeLearner

CFRBudgetExceeded = TraversalBudgetExceeded
from tabletop_rl.core.game import CHANCE, Game



def regret_matching(regrets: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Probabilities over the full action space, proportional to positive regret on ``legal``."""
    out = np.zeros(len(regrets))
    pos = np.maximum(regrets[legal], 0.0)
    total = pos.sum()
    out[legal] = pos / total if total > 0 else 1.0 / len(legal)
    return out


@register_trainer("cfr")
class CFRTrainer(TreeLearner):
    """Full-width CFR over the game's information sets."""

    algo_name = "cfr"
    variant = "cfr"

    def __init__(self, make_game, iterations_per_step: int = 1, chance: str = "auto",
                 alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0, **kw: Any) -> None:
        kw.setdefault("max_nodes_per_traversal", kw.pop("max_nodes_per_iteration", 2_000_000))
        super().__init__(make_game, **kw)
        if chance not in ("auto", "exact", "sample"):
            raise ValueError("chance must be 'auto', 'exact' or 'sample'")
        if chance == "exact" and not self.explicit_chance:
            raise ValueError("chance: exact needs a game with explicit chance nodes")
        self.enumerate_chance = self.explicit_chance and chance != "sample"
        self.iterations_per_step = max(1, int(iterations_per_step))
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)
        self.policy: dict[str, np.ndarray] = {}
        self.regrets: dict[str, np.ndarray] = {}
        self.avg: dict[str, np.ndarray] = {}
        self.owner: dict[str, int] = {}

    # ---------------------------------------------------------- algorithm

    def _strategy(self, key: str, legal: np.ndarray) -> np.ndarray:
        p = self.policy.get(key)
        out = np.zeros(self.num_actions)
        if p is None or p[legal].sum() <= 0:
            out[legal] = 1.0 / len(legal)
        else:
            out[legal] = p[legal] / p[legal].sum()
        return out

    def _start(self) -> Game:
        return self.new_game()  # explicit chance nodes are enumerated or sampled during the traversal

    def traverse(self, game: Game, reach: np.ndarray, player: int) -> np.ndarray:
        """Expected returns of ``game`` under the current policy; updates ``player``'s regrets.

        ``reach[i]`` is player ``i``'s reach probability; ``reach[-1]`` chance's.
        """
        cur = game.current_player()
        if game.is_terminal():
            return self.payoffs(game)
        if cur == CHANCE:
            if not self.enumerate_chance:
                g = game.clone()
                self.sample_chance(g)
                return self.traverse(g, reach, player)
            u = np.zeros(self.num_players)
            for outcome, p in game.chance_outcomes():
                r = reach.copy()
                r[-1] *= p
                u += p * self.traverse(self.child(game, outcome), r, player)
            return u

        legal = self.legal_of(game)
        key = game.infostate_key(cur)
        sigma = self._strategy(key, legal)
        u = np.zeros(self.num_players)
        child_u = {}
        for a in legal:
            r = reach.copy()
            r[cur] *= sigma[a]
            ua = self.traverse(self.child(game, int(a)), r, player)
            child_u[int(a)] = ua
            u += sigma[a] * ua
        if cur != player:
            return u
        cf = float(np.prod(np.delete(reach, cur)))
        if key not in self.regrets:
            self.regrets[key] = np.zeros(self.num_actions)
            self.avg[key] = np.zeros(self.num_actions)
            self.owner[key] = cur
        reg, avg = self.regrets[key], self.avg[key]
        for a in legal:
            reg[a] += cf * (child_u[int(a)][cur] - u[cur])
        w = {"cfr": float(self.iteration), "cfr_plus": float(self.iteration), "dcfr": 1.0}[self.variant]
        avg[legal] += w * reach[cur] * sigma[legal]
        return u

    def _after_pass(self, player: int) -> None:
        t = float(self.iteration)
        if self.variant == "cfr_plus":
            for k, r in self.regrets.items():
                if self.owner[k] == player:
                    np.maximum(r, 0.0, out=r)
        elif self.variant == "dcfr":
            pos_w = t ** self.alpha / (t ** self.alpha + 1.0)
            neg_w = t ** self.beta / (t ** self.beta + 1.0)
            avg_w = (t / (t + 1.0)) ** self.gamma
            for k, r in self.regrets.items():
                if self.owner[k] == player:
                    r[:] = np.where(r > 0, r * pos_w, r * neg_w)
                    self.avg[k] *= avg_w
        self._update_policy(player)  # alternating updates: the next player sees the new policy

    def _update_policy(self, player: int | None = None) -> None:
        for k, r in self.regrets.items():
            if player is None or self.owner[k] == player:
                pos = np.maximum(r, 0.0)
                if pos.sum() > 0:
                    self.policy[k] = pos / pos.sum()
                else:
                    self.policy.pop(k, None)  # uniform over legal actions

    def _work(self) -> Iterator[Any]:
        while True:
            for _ in range(self.iterations_per_step):
                self.iteration += 1
                for player in range(self.num_players):
                    self.begin_traversal()
                    self.traverse(self._start(), np.ones(self.num_players + 1), player)
                    self._after_pass(player)
                    yield self.end_traversal()
            yield ITERATION_DONE

    def average_policy(self) -> dict[str, np.ndarray]:
        out = {}
        for k, a in self.avg.items():
            s = a.sum()
            if s > 0:
                out[k] = a / s
        return out

    def metrics(self) -> dict[str, float]:
        return {**super().metrics(), "infosets": float(len(self.regrets))}

    def trainer_state(self) -> dict[str, Any]:
        return {**super().trainer_state(), "regrets": self.regrets, "avg": self.avg, "policy": self.policy,
                "owner": self.owner}

    def load_trainer_state(self, state, policies) -> None:
        super().load_trainer_state(state, policies)
        self.regrets = {k: np.asarray(v) for k, v in state.get("regrets", {}).items()}
        self.avg = {k: np.asarray(v) for k, v in state.get("avg", {}).items()}
        self.policy = {k: np.asarray(v) for k, v in state.get("policy", {}).items()}
        self.owner = dict(state.get("owner", {}))

    def hparams(self) -> dict[str, Any]:
        h = {"variant": self.variant, "enumerate_chance": self.enumerate_chance}
        if self.variant == "dcfr":
            h.update(alpha=self.alpha, beta=self.beta, gamma=self.gamma)
        return h


@register_trainer("cfr_plus")
class CFRPlusTrainer(CFRTrainer):
    algo_name = variant = "cfr_plus"


@register_trainer("dcfr")
class DCFRTrainer(CFRTrainer):
    algo_name = variant = "dcfr"
