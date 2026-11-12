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

Changed: the networks come from this library's model zoo (the advantage
network's policy head is read as advantages, the strategy network is a
policy whose softmax over *legal* actions is fitted to the strategy; OpenSpiel
fits an unmasked softmax); the strategy network is trained a little every
iteration (``policy_network_train_steps``) instead of once at the end, so the
learner has a playable policy at any time; minibatches by default (OpenSpiel's
default trains on the whole memory); smaller default memories; chance is
sampled by dealing a fresh game per traversal (see ``tree_base``); utilities
are this library's final reward; a step budget per traversal.

External sampling explores every action of the traversing player, so like
``cfr`` and ``es_mccfr`` this is practical only on small rule variants.

Reference: Brown et al., "Deep Counterfactual Regret Minimization", ICML 2019.
"""

from __future__ import annotations

import copy
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.nn.functional as F

from icecream import Game, RuleConfig
from icecream_rl.agents.neural import NeuralAgent
from icecream_rl.algos.registry import register_trainer
from icecream_rl.algos.tree_base import ITERATION_DONE, PAUSE, Reservoir, TreeTrainerBase
from icecream_rl.models.registry import build_model
from icecream_rl.obs.registry import get_obs_view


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


class NeuralPolicyMixin:
    """Acting and checkpoints for tree learners whose playable policy is ``self.model``."""

    def _policy_probs(self, obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        was_training = self.model.training  # a league may ask mid-fit (see tree_base.PAUSE)
        self.model.eval()
        with torch.no_grad():
            out = self.model(
                torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device),
                state=None, mask=torch.as_tensor(masks, dtype=torch.bool, device=self.device),
                privileged=None,
            )
        self.model.train(was_training)
        return F.softmax(out.logits, dim=-1).cpu().numpy()

    def _act(self, obs, masks, infos) -> np.ndarray:
        probs = self._policy_probs(obs, masks)
        actions = np.zeros(len(masks), dtype=np.int64)
        for k, p in enumerate(probs):
            legal = np.flatnonzero(masks[k])
            pl = p[legal] / p[legal].sum()
            actions[k] = legal[int(self.rng.choice(len(legal), p=pl))]
        return actions

    def policy_agent(self, frozen: bool) -> Any:
        m = copy.deepcopy(self.model) if frozen else self.model
        return NeuralAgent(model=m, temperature=1.0, device=str(self.device))

    def _net_manifest(self, hparams: dict) -> Any:
        return self._manifest(self.model.__class__.__name__, self.model_cfg, self.model.obs_view, hparams)


@register_trainer("deep_cfr")
class DeepCFRTrainer(NeuralPolicyMixin, TreeTrainerBase):
    algo_name = "deep_cfr"

    def __init__(
        self,
        model: Any,
        rules: Optional[RuleConfig] = None,
        advantage_model: Optional[dict[str, Any]] = None,
        num_traversals: int = 20,
        learning_rate: float = 1e-4,
        batch_size_advantage: int = 1024,
        batch_size_strategy: int = 1024,
        memory_capacity: int = 100_000,
        advantage_network_train_steps: int = 100,
        policy_network_train_steps: int = 100,
        reinitialize_advantage_networks: bool = True,
        max_nodes_per_traversal: int = 2_000_000,
        model_cfg: Optional[dict[str, Any]] = None,
        seed: Optional[int] = None,
        device: str = "cpu",
        max_total_steps: int = 0,
    ) -> None:
        super().__init__(rules, seed, device, max_nodes_per_traversal)
        if model.obs_view != "flat":
            raise ValueError(f"{self.algo_name} needs a flat-observation model such as flat_mlp")
        self.model = model.to(self.device)
        self.model_cfg = dict(model_cfg or {})
        self.adv_cfg = dict(advantage_model or self.model_cfg)
        if advantage_model:
            from icecream_rl.experiments.pipeline import resolve_model_cfg

            self.adv_cfg = resolve_model_cfg(dict(advantage_model), self.rules)
        self.flat = get_obs_view("flat")
        self.lr = learning_rate
        self.num_traversals = num_traversals
        self.batch_adv = batch_size_advantage
        self.batch_strat = batch_size_strategy
        self.adv_steps = advantage_network_train_steps
        self.policy_steps = policy_network_train_steps
        self.reinit = reinitialize_advantage_networks
        self.hparams = dict(
            advantage_model=advantage_model, num_traversals=num_traversals,
            learning_rate=learning_rate, batch_size_advantage=batch_size_advantage,
            batch_size_strategy=batch_size_strategy, memory_capacity=memory_capacity,
            advantage_network_train_steps=advantage_network_train_steps,
            policy_network_train_steps=policy_network_train_steps,
            reinitialize_advantage_networks=reinitialize_advantage_networks,
        )
        self.adv_nets = [build_model(self.adv_cfg).to(self.device) for _ in range(self.num_players)]
        self.adv_opts = [torch.optim.Adam(n.parameters(), lr=learning_rate) for n in self.adv_nets]
        self.policy_opt = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.adv_memories = [Reservoir(memory_capacity, self.rng) for _ in range(self.num_players)]
        self.strategy_memory = Reservoir(memory_capacity, self.rng)
        self.iteration = 1  # Deep CFR counts iterations from 1 (it weights samples by them)
        self.last_losses: dict[str, float] = {}

    # --------------------------------------------------------- traversal

    def _advantages(self, player: int, obs: np.ndarray) -> np.ndarray:
        net = self.adv_nets[player]
        net.eval()
        with torch.no_grad():
            out = net(torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1),
                      state=None, mask=torch.ones((1, self.num_actions), dtype=torch.bool, device=self.device),
                      privileged=None)
        return out.logits[0].cpu().numpy()

    def _traverse(self, game: Game, player: int) -> float:
        if game.is_terminal:
            return float(self.payoffs(game)[player])
        cur = game.current_player
        legal = self.legal_of(game)
        mask = game.legal_mask()
        obs = self.flat(game.infoset())
        strategy = regret_matching(self._advantages(cur, obs), legal, self.num_actions)
        if cur == player:
            values = np.zeros(self.num_actions)
            for a in legal:
                values[a] = self._traverse(self.child(game, a), player)
            cfv = float(np.dot(strategy[legal], values[legal]))
            regrets = np.zeros(self.num_actions, dtype=np.float32)
            regrets[legal] = values[legal] - cfv
            self.adv_memories[player].add(obs=obs, iteration=float(self.iteration), advantage=regrets)
            return cfv
        self.strategy_memory.add(obs=obs, mask=mask, iteration=float(self.iteration),
                                 strategy=strategy.astype(np.float32))
        p = strategy[legal] / strategy[legal].sum()
        self.step(game, legal[int(self.rng.choice(len(legal), p=p))])
        return self._traverse(game, player)

    # ---------------------------------------------------------- learning

    def _learn_advantage(self, player: int) -> Iterator[Any]:
        """A generator (pausing after each gradient step); returns the last loss."""
        mem = self.adv_memories[player]
        if len(mem) == 0:
            return None
        if self.reinit:
            self.adv_nets[player] = build_model(self.adv_cfg).to(self.device)
            self.adv_opts[player] = torch.optim.Adam(self.adv_nets[player].parameters(), lr=self.lr)
        net, opt = self.adv_nets[player], self.adv_opts[player]
        net.train()
        loss = None
        for _ in range(self.adv_steps):
            b = mem.sample(self.batch_adv)
            obs = torch.as_tensor(b["obs"], dtype=torch.float32, device=self.device)
            w = torch.as_tensor(b["iteration"], dtype=torch.float32, device=self.device).sqrt().unsqueeze(1)
            target = torch.as_tensor(b["advantage"], dtype=torch.float32, device=self.device)
            out = net(obs, state=None, mask=torch.ones_like(target, dtype=torch.bool), privileged=None).logits
            loss = F.mse_loss(w * out, w * target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            yield PAUSE
        net.eval()
        return float(loss.item())

    def _learn_strategy(self) -> Iterator[Any]:
        """A generator (pausing after each gradient step); returns the last loss."""
        mem = self.strategy_memory
        if len(mem) == 0:
            return None
        self.model.train()
        loss = None
        for _ in range(self.policy_steps):
            b = mem.sample(self.batch_strat)
            obs = torch.as_tensor(b["obs"], dtype=torch.float32, device=self.device)
            mask = torch.as_tensor(b["mask"], dtype=torch.bool, device=self.device)
            w = torch.as_tensor(b["iteration"], dtype=torch.float32, device=self.device).sqrt().unsqueeze(1)
            target = torch.as_tensor(b["strategy"], dtype=torch.float32, device=self.device)
            probs = F.softmax(self.model(obs, state=None, mask=mask, privileged=None).logits, dim=-1)
            loss = F.mse_loss(w * probs, w * target)
            self.policy_opt.zero_grad()
            loss.backward()
            self.policy_opt.step()
            yield PAUSE
        self.model.eval()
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
                    self.last_losses[f"p{player}_loss"] = loss
            loss = yield from self._learn_strategy()
            if loss is not None:
                self.last_losses["policy_loss"] = loss
            self.iteration += 1
            yield ITERATION_DONE

    def metrics(self) -> dict[str, float]:
        return {"loss": self.last_losses.get("policy_loss", 0.0), "iteration": float(self.iteration),
                "samples": float(len(self.strategy_memory)), "steps": float(self.total_steps),
                **{k: v for k, v in self.last_losses.items() if k != "policy_loss"},
                "policy_loss": self.last_losses.get("policy_loss", 0.0)}

    # -------------------------------------------------------- checkpoints

    def save_checkpoint(self, path: str):
        manifest = self._net_manifest(self.hparams)
        self._write(path, {
            "manifest": manifest.to_dict(),
            "model_state_dict": self.model.state_dict(),
            "advantage_state_dicts": [n.state_dict() for n in self.adv_nets],
            "advantage_model_cfg": self.adv_cfg,
            "policy_optimizer": self.policy_opt.state_dict(),
        })
        return manifest

    def load_checkpoint(self, path: str) -> None:
        ckpt = self._read(path)
        self.model.load_state_dict(ckpt["model_state_dict"])
        for n, sd in zip(self.adv_nets, ckpt["advantage_state_dicts"]):
            n.load_state_dict(sd)
        self.policy_opt.load_state_dict(ckpt["policy_optimizer"])
        self.iteration = max(1, self.iteration)
