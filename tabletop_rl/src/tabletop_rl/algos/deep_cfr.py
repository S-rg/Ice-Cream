"""Deep CFR: regret minimization with neural advantage and strategy networks.

Adapted from OpenSpiel's ``open_spiel/python/pytorch/deep_cfr.py``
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

Kept from OpenSpiel: per iteration and per player, ``num_traversals``
external-sampling traversals; at the traversing player's nodes every legal
action is explored and the sampled regrets ``v(a) - sum_b sigma(b) v(b)`` go to
that player's advantage memory; at other players' nodes one action is sampled
from their regret-matched strategy, which goes to the strategy memory; the
strategy comes from regret matching on the advantage network's positive
outputs over legal actions, or the legal action with the largest advantage
when none is positive; reservoir memories; advantage and strategy losses are
MSE weighted by ``sqrt(iteration)`` (linear CFR weighting); advantage
networks are reinitialized before each training (``reinitialize_advantage_networks``).

Changed: the networks are built from this library's model config (the
advantage network's ``q`` head, or its logits, read as advantages; the strategy
network is a policy whose softmax over *legal* actions is fitted to the
strategy, where OpenSpiel fits an unmasked softmax); the strategy network is
trained a little every iteration (``policy_network_train_steps``) instead of
once at the end, so the learner has a playable policy at any time; minibatches
by default (OpenSpiel trains on the whole memory); smaller default memories;
explicit chance nodes are sampled where they occur (games that deal at
``reset`` are sampled by dealing a fresh game per traversal, see
``tree_base``); a step budget per traversal.

External sampling explores every action of the traversing player, so like
``cfr`` and ``es_mccfr`` this is for small and medium games.

Reference: Brown et al., "Deep Counterfactual Regret Minimization", ICML 2019.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.nn.functional as F

from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.algos.seat_base import q_values
from tabletop_rl.algos.tree_base import ITERATION_DONE, PAUSE, NeuralTreeLearner, Reservoir
from tabletop_rl.core.game import CHANCE, Game


def regret_matching(raw: np.ndarray, legal: np.ndarray, num_actions: int) -> np.ndarray:
    """Strategy over the full action space from raw advantages/regrets."""
    out = np.zeros(num_actions)
    pos = np.maximum(raw[legal], 0.0)
    total = pos.sum()
    if total > 0:
        out[legal] = pos / total
    else:
        out[legal[int(np.argmax(raw[legal]))]] = 1.0
    return out


@register_trainer("deep_cfr")
class DeepCFRTrainer(NeuralTreeLearner):
    algo_name = "deep_cfr"
    required_capabilities = ("clone",)

    def __init__(self, make_game, advantage_model: Optional[dict[str, Any]] = None, num_traversals: int = 20,
                 learning_rate: float = 1e-4, batch_size_advantage: int = 1024, batch_size_strategy: int = 1024,
                 memory_capacity: int = 100_000, advantage_network_train_steps: int = 100,
                 policy_network_train_steps: int = 100, reinitialize_advantage_networks: bool = True,
                 **kw: Any) -> None:
        super().__init__(make_game, **kw)
        self.adv_cfg = dict(advantage_model) if advantage_model else None
        self.lr = float(learning_rate)
        self.num_traversals = int(num_traversals)
        self.batch_adv, self.batch_strat = int(batch_size_advantage), int(batch_size_strategy)
        self.adv_steps, self.policy_steps = int(advantage_network_train_steps), int(policy_network_train_steps)
        self.reinit = bool(reinitialize_advantage_networks)
        self._hp = dict(advantage_model=advantage_model, num_traversals=num_traversals, learning_rate=learning_rate,
                        batch_size_advantage=batch_size_advantage, batch_size_strategy=batch_size_strategy,
                        memory_capacity=memory_capacity, advantage_network_train_steps=advantage_network_train_steps,
                        policy_network_train_steps=policy_network_train_steps,
                        reinitialize_advantage_networks=reinitialize_advantage_networks)
        self.adv_nets = [self.build_net(self.adv_cfg) for _ in range(self.num_players)]
        self.adv_opts = [torch.optim.Adam(n.parameters(), lr=self.lr) for n in self.adv_nets]
        self.policy_opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.adv_memories = [Reservoir(memory_capacity, self.rng) for _ in range(self.num_players)]
        self.strategy_memory = Reservoir(memory_capacity, self.rng)
        self.iteration = 1  # Deep CFR counts iterations from 1 (it weights samples by them)
        self.last_losses: dict[str, float] = {}

    def hparams(self) -> dict[str, Any]:
        return dict(self._hp)

    # --------------------------------------------------------- traversal

    def _traverse(self, game: Game, player: int) -> float:
        if game.current_player() == CHANCE:
            self.sample_chance(game)
        if game.is_terminal():
            return float(self.payoffs(game)[player])
        cur = game.current_player()
        legal = self.legal_of(game)
        mask = game.legal_mask()
        obs = game.observation(cur)
        strategy = regret_matching(self.raw_outputs(self.adv_nets[cur], [obs])[0], legal, self.num_actions)
        if cur == player:
            values = np.zeros(self.num_actions)
            for a in legal:
                values[a] = self._traverse(self.child(game, int(a)), player)
            cfv = float(np.dot(strategy[legal], values[legal]))
            regrets = np.zeros(self.num_actions, dtype=np.float32)
            regrets[legal] = values[legal] - cfv
            self.adv_memories[player].add(obs=obs, iteration=float(self.iteration), advantage=regrets)
            return cfv
        self.strategy_memory.add(obs=obs, mask=mask, iteration=float(self.iteration),
                                 strategy=strategy.astype(np.float32))
        p = strategy[legal] / strategy[legal].sum()
        self.step(game, int(legal[int(self.rng.choice(len(legal), p=p))]))
        return self._traverse(game, player)

    # ---------------------------------------------------------- learning

    def _learn_advantage(self, player: int) -> Iterator[Any]:
        """A generator (pausing after each gradient step); returns the last loss."""
        mem = self.adv_memories[player]
        if len(mem) == 0:
            return None
        if self.reinit:
            self.adv_nets[player] = self.build_net(self.adv_cfg)
            self.adv_opts[player] = torch.optim.Adam(self.adv_nets[player].parameters(), lr=self.lr)
        net, opt = self.adv_nets[player], self.adv_opts[player]
        loss = None
        for _ in range(self.adv_steps):
            b = mem.sample(self.batch_adv)
            w = torch.as_tensor(b["iteration"], dtype=torch.float32, device=self.device).sqrt().unsqueeze(1)
            target = torch.as_tensor(b["advantage"], dtype=torch.float32, device=self.device)
            net.train()
            out = q_values(net, self.obs_batch(b["obs"]), torch.ones_like(target, dtype=torch.bool), masked=False)
            loss = F.mse_loss(w * out, w * target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            net.eval()
            yield PAUSE
        return float(loss.item())

    def _learn_strategy(self) -> Iterator[Any]:
        mem = self.strategy_memory
        if len(mem) == 0:
            return None
        loss = None
        for _ in range(self.policy_steps):
            b = mem.sample(self.batch_strat)
            mask = torch.as_tensor(b["mask"], dtype=torch.bool, device=self.device)
            w = torch.as_tensor(b["iteration"], dtype=torch.float32, device=self.device).sqrt().unsqueeze(1)
            target = torch.as_tensor(b["strategy"], dtype=torch.float32, device=self.device)
            self.model.train()
            probs = F.softmax(self.model(self.obs_batch(b["obs"]), None, mask).logits, dim=-1)
            loss = F.mse_loss(w * probs, w * target)
            self.policy_opt.zero_grad()
            loss.backward()
            self.policy_opt.step()
            self.model.eval()
            yield PAUSE
        return float(loss.item())

    def _work(self) -> Iterator[Any]:
        while True:
            for player in range(self.num_players):
                for _ in range(self.num_traversals):
                    self.begin_traversal()
                    self._traverse(self.new_game(), player)
                    yield self.end_traversal()
                loss = yield from self._learn_advantage(player)
                if loss is not None:
                    self.last_losses[f"p{player}_advantage_loss"] = loss
            loss = yield from self._learn_strategy()
            if loss is not None:
                self.last_losses["policy_loss"] = loss
            self.iteration += 1
            yield ITERATION_DONE

    def metrics(self) -> dict[str, float]:
        return {**super().metrics(), "samples": float(len(self.strategy_memory)), **self.last_losses}

    def trainer_state(self) -> dict[str, Any]:
        return {**super().trainer_state(), "advantage_nets": [n.state_dict() for n in self.adv_nets],
                "policy_optimizer": self.policy_opt.state_dict()}

    def load_trainer_state(self, state, policies) -> None:
        super().load_trainer_state(state, policies)
        for n, sd in zip(self.adv_nets, state.get("advantage_nets", [])):
            n.load_state_dict(sd)
        if "policy_optimizer" in state:
            self.policy_opt.load_state_dict(state["policy_optimizer"])
        self.iteration = max(1, self.iteration)
