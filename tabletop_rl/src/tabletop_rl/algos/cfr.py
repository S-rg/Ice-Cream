"""Counterfactual Regret Minimization (chance sampling).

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

Kept from RLCard: one iteration traverses the tree once per player from a
freshly dealt game (chance outcomes are fixed by the deal, which is the chance
sampling); every legal action is explored at every node; regrets weighted by
the opponents' reach probability; the average policy accumulated with weight
``iteration * own reach * action probability``; regret matching (uniform when no
positive regret) recomputed after each iteration; information sets keyed by
the player's observation.

Changed: branches are explored on ``Game.copy()`` instead of
``env.step()``/``env.step_back()``; terminal utilities are this library's final
reward ``(mean opponent score - own score) / 10``; keys are a hash of the flat
observation; unseen information sets are uniform over legal actions without
writing into the current policy (RLCard's ``action_probs`` stored that default
into ``self.policy`` even when reading the average policy); a node budget
stops runaway traversals; tables are saved in this library's checkpoint format
instead of pickles.

Full-width CFR visits every legal action at every node, so the work grows
exponentially with game length. It is practical only on small variants of
Ice Cream (few slots, few turns, e.g. ``max_turns: 4``, ``initial_slots: 2``).
``max_nodes_per_iteration`` turns an infeasible configuration into a clear error
instead of a run that never finishes.

Reference: Zinkevich et al., "Regret Minimization in Games with Incomplete
Information", NeurIPS 2007; Lanctot et al., "Monte Carlo Sampling for Regret
Minimization in Extensive Games", NeurIPS 2009.
"""

from __future__ import annotations

import os
from typing import Any, Optional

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
from icecream_rl.agents.tabular import CFRPolicyAgent, infoset_key
from icecream_rl.algos.base import CheckpointManifest, Trainer, check_flat_obs_version
from icecream_rl.algos.registry import register_trainer
from icecream_rl.rollout.rewards import compute_final_reward


class CFRBudgetExceeded(RuntimeError):
    pass


@register_trainer("cfr")
class CFRTrainer(Trainer):
    """Chance-sampling CFR over Ice Cream information sets."""

    uses_model = False
    algo_name = "cfr"
    eval_temperature = 1.0  # the average policy is a mixed strategy

    def __init__(
        self,
        model: Any = None,
        rules: Optional[RuleConfig] = None,
        iterations_per_step: int = 1,
        max_nodes_per_iteration: int = 2_000_000,
        seed: Optional[int] = None,
        device: str = "cpu",
        max_total_steps: int = 0,
    ) -> None:
        self.rules = rules if rules is not None else RuleConfig()
        self.num_players = self.rules.num_players
        self.num_actions = ActionLayout(self.rules.num_players, self.rules.max_slots).total_actions
        self.iterations_per_step = iterations_per_step
        self.max_nodes = max_nodes_per_iteration
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)
        self.policy: dict[str, np.ndarray] = {}
        self.average_policy: dict[str, np.ndarray] = {}
        self.regrets: dict[str, np.ndarray] = {}
        self.iteration = 0
        self.total_steps = 0  # game-tree nodes visited
        self._nodes = 0

    # ---------------------------------------------------------- algorithm

    def _strategy(self, key: str, legal: np.ndarray) -> np.ndarray:
        probs = self.policy.get(key)
        out = np.zeros(self.num_actions)
        if probs is None or probs[legal].sum() <= 0:
            out[legal] = 1.0 / len(legal)
        else:
            out[legal] = probs[legal] / probs[legal].sum()
        return out

    def _payoffs(self, game: Game) -> np.ndarray:
        scores = game.returns()
        return np.array([compute_final_reward(scores, seat=p) for p in range(self.num_players)])

    def traverse_tree(self, game: Game, probs: np.ndarray, player_id: int) -> np.ndarray:
        self._nodes += 1
        if self._nodes > self.max_nodes:
            raise CFRBudgetExceeded(
                f"One CFR iteration visited more than {self.max_nodes:,} nodes. Full-width "
                "CFR is only practical on small rule variants (e.g. max_turns: 4, "
                "initial_slots: 2); shrink the rules or raise max_nodes_per_iteration."
            )
        if game.is_terminal:
            return self._payoffs(game)

        current = game.current_player
        mask = game.legal_mask()
        legal = np.flatnonzero(mask)
        key = infoset_key(game.infoset())
        action_probs = self._strategy(key, legal)

        state_utility = np.zeros(self.num_players)
        action_utilities: dict[int, np.ndarray] = {}
        for a in legal:
            p = action_probs[a]
            new_probs = probs.copy()
            new_probs[current] *= p
            child = game.copy()
            child.step(int(a))
            u = self.traverse_tree(child, new_probs, player_id)
            state_utility += p * u
            action_utilities[int(a)] = u

        if current != player_id:
            return state_utility

        player_prob = probs[current]
        cf_prob = float(np.prod(probs[:current]) * np.prod(probs[current + 1:]))
        if key not in self.regrets:
            self.regrets[key] = np.zeros(self.num_actions)
        if key not in self.average_policy:
            self.average_policy[key] = np.zeros(self.num_actions)
        for a in legal:
            self.regrets[key][a] += cf_prob * (
                action_utilities[int(a)][current] - state_utility[current]
            )
            self.average_policy[key][a] += self.iteration * player_prob * action_probs[a]
        return state_utility

    def regret_matching(self, key: str) -> np.ndarray:
        regret = self.regrets[key]
        positive = np.maximum(regret, 0.0)
        total = positive.sum()
        if total > 0:
            return positive / total
        return np.full(self.num_actions, 1.0 / self.num_actions)

    def update_policy(self) -> None:
        for key in self.regrets:
            self.policy[key] = self.regret_matching(key)

    def train_iteration(self) -> None:
        self.iteration += 1
        for player_id in range(self.num_players):
            game = Game(self.rules)
            game.reset(int(self.rng.integers(0, 2**31 - 1)))
            self._nodes = 0
            self.traverse_tree(game, np.ones(self.num_players), player_id)
            self.total_steps += self._nodes
        self.update_policy()

    def train_step(self) -> dict[str, float]:
        for _ in range(self.iterations_per_step):
            self.train_iteration()
        return {
            "loss": 0.0,
            "iteration": float(self.iteration),
            "infosets": float(len(self.regrets)),
            "steps": float(self.total_steps),
        }

    # -------------------------------------------------------- evaluation

    def eval_agents(self) -> tuple[list[Any], list[str]]:
        return [CFRPolicyAgent(self.average_policy, self.num_actions)], ["policy"]

    def snapshot_agents(self) -> list[Any]:
        frozen = {k: v.copy() for k, v in self.average_policy.items()}
        return [CFRPolicyAgent(frozen, self.num_actions)]

    # ------------------------------------------------------- checkpoints

    def save_checkpoint(self, path: str) -> CheckpointManifest:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        manifest = CheckpointManifest(
            model_name="CFRPolicyAgent",
            config={},
            obs_view="flat",
            icecream_version=icecream_ver,
            action_layout_version=ACTION_LAYOUT_VERSION,
            infoset_schema_version=INFOSET_SCHEMA_VERSION,
            rules_hash=self.rules.rule_hash(),
            total_steps=self.total_steps,
            algo_name=self.algo_name,
            hparams={"iteration": self.iteration, "num_actions": self.num_actions},
        )
        tables = {
            name: {k: v.tolist() for k, v in table.items()}
            for name, table in (
                ("policy", self.policy),
                ("average_policy", self.average_policy),
                ("regrets", self.regrets),
            )
        }
        torch.save({"manifest": manifest.to_dict(), "tables": tables}, path)
        return manifest

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        m = ckpt["manifest"]
        check_flat_obs_version(m)
        if m.get("algo_name") != self.algo_name:
            raise ValueError(f"{path} is not a CFR checkpoint")
        if m.get("rules_hash") != self.rules.rule_hash():
            raise ValueError("CFR checkpoint was trained under different rules")
        t = ckpt["tables"]
        self.policy = {k: np.array(v) for k, v in t["policy"].items()}
        self.average_policy = {k: np.array(v) for k, v in t["average_policy"].items()}
        self.regrets = {k: np.array(v) for k, v in t["regrets"].items()}
        self.iteration = int(m["hparams"]["iteration"])
        self.total_steps = int(m.get("total_steps", 0))
