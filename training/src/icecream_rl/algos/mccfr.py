"""Monte Carlo CFR: outcome sampling (``os_mccfr``) and external sampling (``es_mccfr``).

Adapted from OpenSpiel's ``open_spiel/python/algorithms/mccfr.py``,
``outcome_sampling_mccfr.py`` and ``external_sampling_mccfr.py``
(https://github.com/google-deepmind/open_spiel), distributed under the Apache
License, Version 2.0 (see ``licenses/Apache-2.0.txt``):

    Copyright 2019 DeepMind Technologies Limited

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

         http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

Kept from OpenSpiel: one iteration is one traversal per player as the
updating player; regret matching on cumulative regrets (uniform with no
positive regret); tables start at 1e-6 per legal action; **outcome sampling**
samples one trajectory, with the updating player exploring by
``expl * uniform + (1 - expl) * policy`` (``expl`` = 0.6), and updates regrets
and the average policy with OpenSpiel's reach and sampling corrections (the
optional baseline is the vanilla 0); **external sampling** walks every action
of the updating player, samples the others from their current policies, and
uses OpenSpiel's default "simple" averaging (the average policy of player
``i + 1`` is updated on player ``i``'s pass, as in Pluribus).

Changed: information sets are keyed by a hash of the player's flat
observation (the existing ``cfr`` trainer's key, an imperfect-recall
abstraction of the full history OpenSpiel uses); tables hold one entry per
action of the full action space (zero for illegal actions) so the existing
CFR policy agent and checkpoint format apply; chance is sampled by dealing a
fresh game per traversal (see ``tree_base``); utilities are this library's
final reward; external sampling's "full" averaging mode is not offered, since
it enumerates chance outcomes; a step budget per traversal turns infeasible
rule variants into a clear error.

Tables grow with every information set visited. Outcome sampling visits one
trajectory per traversal, so it runs on any ruleset, but in the full game
almost every information set is new, which uses memory quickly. External
sampling branches on every action of the updating player and is practical
only on small variants (like ``cfr_tiny.yaml``).

Reference: Lanctot et al., "Monte Carlo Sampling for Regret Minimization in
Extensive Games", NeurIPS 2009.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional

import numpy as np
import torch

from icecream import Game, RuleConfig
from icecream_rl.agents.tabular import CFRPolicyAgent, infoset_key
from icecream_rl.algos.registry import register_trainer
from icecream_rl.algos.tree_base import ITERATION_DONE, TreeTrainerBase

REGRET, AVG = 0, 1


class MCCFRTrainerBase(TreeTrainerBase):
    uses_model = False

    def __init__(
        self,
        model: Any = None,
        rules: Optional[RuleConfig] = None,
        max_nodes_per_traversal: int = 2_000_000,
        seed: Optional[int] = None,
        device: str = "cpu",
        max_total_steps: int = 0,
    ) -> None:
        super().__init__(rules, seed, device, max_nodes_per_traversal)
        self.tables: dict[str, list[np.ndarray]] = {}

    # ----------------------------------------------------------- tables

    def _lookup(self, key: str, legal: np.ndarray) -> list[np.ndarray]:
        entry = self.tables.get(key)
        if entry is None:
            regrets = np.zeros(self.num_actions)
            avg = np.zeros(self.num_actions)
            regrets[legal] = 1e-6  # a uniform start, erased quickly
            avg[legal] = 1e-6
            entry = self.tables[key] = [regrets, avg]
        return entry

    @staticmethod
    def _regret_matching(regrets: np.ndarray, legal: np.ndarray) -> np.ndarray:
        pos = np.maximum(regrets[legal], 0.0)
        total = pos.sum()
        if total <= 0:
            return np.full(len(legal), 1.0 / len(legal))
        return pos / total

    def average_policy(self) -> dict[str, np.ndarray]:
        out = {}
        for key, (_, avg) in self.tables.items():
            s = avg.sum()
            out[key] = avg / s if s > 0 else avg
        return out

    # ---------------------------------------------------------- playing

    def _act(self, obs, masks, infos) -> np.ndarray:
        actions = np.zeros(len(infos), dtype=np.int64)
        for k, (info, mask) in enumerate(zip(infos, masks)):
            legal = np.flatnonzero(mask)
            entry = self.tables.get(infoset_key(info))
            p = entry[AVG][legal] if entry is not None else np.ones(len(legal))
            p = p / p.sum() if p.sum() > 0 else np.full(len(legal), 1.0 / len(legal))
            actions[k] = legal[int(self.rng.choice(len(legal), p=p))]
        return actions

    def policy_agent(self, frozen: bool) -> Any:
        avg = self.average_policy()  # fresh arrays: a snapshot either way
        return CFRPolicyAgent(avg, self.num_actions, temperature=1.0)

    def metrics(self) -> dict[str, float]:
        return {"loss": 0.0, "iteration": float(self.iteration),
                "infosets": float(len(self.tables)), "steps": float(self.total_steps)}

    # -------------------------------------------------------- checkpoints

    def save_checkpoint(self, path: str):
        manifest = self._manifest("CFRPolicyAgent", {}, "flat", {})
        tables = {
            "average_policy": {k: v.tolist() for k, v in self.average_policy().items()},
            "regrets": {k: e[REGRET].tolist() for k, e in self.tables.items()},
            "avg_sums": {k: e[AVG].tolist() for k, e in self.tables.items()},
        }
        self._write(path, {"manifest": manifest.to_dict(), "tables": tables})
        return manifest

    def load_checkpoint(self, path: str) -> None:
        t = self._read(path)["tables"]
        self.tables = {k: [np.array(t["regrets"][k]), np.array(t["avg_sums"][k])] for k in t["regrets"]}


@register_trainer("os_mccfr")
class OutcomeSamplingMCCFRTrainer(MCCFRTrainerBase):
    algo_name = "os_mccfr"

    def __init__(self, *args: Any, exploration: float = 0.6, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.expl = float(exploration)

    def _work(self) -> Iterator[Any]:
        while True:
            for player in range(self.num_players):
                self.begin_traversal()
                self._episode(self.new_game(), player, 1.0, 1.0, 1.0)
                yield self.end_traversal()
            self.iteration += 1
            yield ITERATION_DONE

    def _episode(self, game: Game, player: int, my_reach: float, opp_reach: float,
                 sample_reach: float) -> float:
        if game.is_terminal:
            return float(self.payoffs(game)[player])
        cur = game.current_player
        legal = self.legal_of(game)
        n = len(legal)
        key = infoset_key(game.infoset())
        entry = self._lookup(key, legal)
        policy = self._regret_matching(entry[REGRET], legal)
        if cur == player:
            sample_policy = self.expl * np.full(n, 1.0 / n) + (1.0 - self.expl) * policy
        else:
            sample_policy = policy
        sampled = int(self.rng.choice(n, p=sample_policy))
        self.step(game, legal[sampled])
        if cur == player:
            new_my, new_opp = my_reach * policy[sampled], opp_reach
        else:
            new_my, new_opp = my_reach, opp_reach * policy[sampled]
        child_value = self._episode(game, player, new_my, new_opp, sample_reach * sample_policy[sampled])

        # Vanilla outcome sampling (baseline 0): only the sampled action has a value.
        child_values = np.zeros(n)
        child_values[sampled] = child_value / sample_policy[sampled]
        value_estimate = float(np.dot(policy, child_values))

        if cur == player:
            cf_value = value_estimate * opp_reach / sample_reach
            entry[REGRET][legal] += child_values * opp_reach / sample_reach - cf_value
            entry[AVG][legal] += my_reach * policy / sample_reach
        return value_estimate


@register_trainer("es_mccfr")
class ExternalSamplingMCCFRTrainer(MCCFRTrainerBase):
    algo_name = "es_mccfr"

    def _work(self) -> Iterator[Any]:
        while True:
            for player in range(self.num_players):
                self.begin_traversal()
                self._update_regrets(self.new_game(), player)
                yield self.end_traversal()
            self.iteration += 1
            yield ITERATION_DONE

    def _update_regrets(self, game: Game, player: int) -> float:
        if game.is_terminal:
            return float(self.payoffs(game)[player])
        cur = game.current_player
        legal = self.legal_of(game)
        n = len(legal)
        key = infoset_key(game.infoset())
        entry = self._lookup(key, legal)
        policy = self._regret_matching(entry[REGRET], legal)

        value = 0.0
        child_values = np.zeros(n)
        if cur != player:
            a = int(self.rng.choice(n, p=policy))
            self.step(game, legal[a])
            value = self._update_regrets(game, player)
        else:
            for i in range(n):
                child_values[i] = self._update_regrets(self.child(game, legal[i]), player)
            value = float(np.dot(policy, child_values))
            entry[REGRET][legal] += child_values - value
        if cur == (player + 1) % self.num_players:  # "simple" averaging
            entry[AVG][legal] += policy
        return value
