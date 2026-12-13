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

Changed: information sets are keyed by the game's ``infostate_key``; tables
hold one entry per action of the full action space (zero for illegal actions)
so this library's table policy and checkpoint format apply; with explicit chance
nodes one outcome is sampled per chance node visited (as in OpenSpiel); games
that deal at ``reset`` are sampled by dealing a fresh game per traversal (see
``tree_base``); external sampling's "full" averaging mode is not offered; a step
budget per traversal turns infeasible games into a clear error.

Tables grow with every information set visited. Outcome sampling visits one
trajectory per traversal, so it runs on large games (memory permitting);
external sampling branches on every action of the updating player and is for
small and medium games.

Reference: Lanctot et al., "Monte Carlo Sampling for Regret Minimization in
Extensive Games", NeurIPS 2009.
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np

from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.algos.tree_base import ITERATION_DONE, TreeLearner
from tabletop_rl.core.game import CHANCE, Game

REGRET, AVG = 0, 1


class MCCFRTrainerBase(TreeLearner):
    def __init__(self, make_game, **kw: Any) -> None:
        kw.setdefault("max_nodes_per_traversal", 2_000_000)
        super().__init__(make_game, **kw)
        self.tables: dict[str, list[np.ndarray]] = {}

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

    def _decision(self, game: Game) -> None:
        if game.current_player() == CHANCE:
            self.sample_chance(game)

    def average_policy(self) -> dict[str, np.ndarray]:
        out = {}
        for key, (_, avg) in self.tables.items():
            s = avg.sum()
            out[key] = avg / s if s > 0 else avg
        return out

    def metrics(self) -> dict[str, float]:
        return {**super().metrics(), "infosets": float(len(self.tables))}

    def trainer_state(self) -> dict[str, Any]:
        return {**super().trainer_state(), "tables": self.tables}

    def load_trainer_state(self, state, policies) -> None:
        super().load_trainer_state(state, policies)
        self.tables = {k: [np.asarray(v[0]), np.asarray(v[1])] for k, v in state.get("tables", {}).items()}


@register_trainer("os_mccfr")
class OutcomeSamplingMCCFRTrainer(MCCFRTrainerBase):
    algo_name = "os_mccfr"

    def __init__(self, make_game, exploration: float = 0.6, **kw: Any) -> None:
        super().__init__(make_game, **kw)
        self.expl = float(exploration)

    def hparams(self) -> dict[str, Any]:
        return {"exploration": self.expl}

    def _work(self) -> Iterator[Any]:
        while True:
            for player in range(self.num_players):
                self.begin_traversal()
                self._episode(self.new_game(), player, 1.0, 1.0, 1.0)
                yield self.end_traversal()
            self.iteration += 1
            yield ITERATION_DONE

    def _episode(self, game: Game, player: int, my_reach: float, opp_reach: float, sample_reach: float) -> float:
        self._decision(game)
        if game.is_terminal():
            return float(self.payoffs(game)[player])
        cur = game.current_player()
        legal = self.legal_of(game)
        n = len(legal)
        entry = self._lookup(game.infostate_key(cur), legal)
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
        self._decision(game)
        if game.is_terminal():
            return float(self.payoffs(game)[player])
        cur = game.current_player()
        legal = self.legal_of(game)
        n = len(legal)
        entry = self._lookup(game.infostate_key(cur), legal)
        policy = self._regret_matching(entry[REGRET], legal)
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
