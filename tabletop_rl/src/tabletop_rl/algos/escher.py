"""ESCHER: regret minimization without importance sampling, using a learned
history value function.

Adapted from OpenSpiel's ``open_spiel/python/pytorch/escher.py``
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

One iteration, per player ``p``:

1. **Value data.** ``value_traversals`` trajectories where everyone follows
   their regret-matched policy, mixed with ``value_exploration`` uniform play.
   Each visited history gets the target ``importance * (reward + next value)``
   (importance = policy / sampling probability of the action taken). The value
   network for ``p`` is retrained from scratch on them.
2. **Regret data.** ``regret_traversals`` trajectories where ``p`` plays
   uniformly at random and the others follow their regret-matched policies. At
   each of ``p``'s decisions, every legal child is scored by the value network,
   and ``v(a) - sum_b sigma(b) v(b)`` is stored as the regret; the others'
   policies are stored for the average policy. The regret network for ``p`` is
   retrained from scratch.

Then the average-policy network is trained by cross-entropy on the stored
policies. Regret and average-policy samples are weighted by ``t / T`` (linear
CFR). Only one trajectory is followed per traversal, so unlike Deep CFR this
scales to the full game.

Kept from OpenSpiel: the procedure above, its losses, regret matching (the
best legal action when no regret is positive above 1e-6), reservoir memories,
8 epochs per training, and the default sizes (tuned there for Kuhn poker).

Changed:

* ``t`` advances every iteration. OpenSpiel sets ``t = 1`` and never increments
  it, so its linear-CFR weights are all equal; the paper weights by iteration.
* The value network's "history" input is this library's privileged encoding of
  the full game state plus player ``p``'s own flat observation, instead of the
  concatenated information-state tensors of every player.
* Regret and average-policy networks come from the model zoo (any flat model;
  policy head read as regrets / logits). The average policy is fitted with
  illegal actions masked.
* Chance is sampled by dealing a fresh game per traversal (see ``tree_base``),
  utilities are this library's final reward, and memories are smaller by default.

Reference: McAleer et al., "ESCHER: Eschewing Importance Sampling in Games by
Computing a History Value Function to Estimate Regret", ICLR 2023.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from icecream import Game, RuleConfig
from icecream_rl.algos.deep_cfr import NeuralPolicyMixin
from icecream_rl.algos.registry import register_trainer
from icecream_rl.algos.tree_base import ITERATION_DONE, PAUSE, Reservoir, TreeTrainerBase
from icecream_rl.models.registry import build_model
from icecream_rl.obs.flat import FLAT_OBS_DIM
from icecream_rl.obs.privileged import PRIV_DIM, encode_privileged_state
from icecream_rl.obs.registry import get_obs_view

HISTORY_DIM = PRIV_DIM + FLAT_OBS_DIM
EPOCHS = 8


def mlp(in_dim: int, hidden: list[int], out_dim: int) -> nn.Module:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(in_dim, h), nn.ReLU()]
        in_dim = h
    layers.append(nn.Linear(in_dim, out_dim))
    return nn.Sequential(*layers)


def match_regret(raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """OpenSpiel's ``_match_regret`` over the full action space."""
    regrets = np.clip(raw, 0, None) * mask
    total = regrets.sum()
    if total > 1e-6:
        return regrets / total
    policy = np.zeros_like(regrets)
    legal = np.flatnonzero(mask)
    policy[legal[int(np.argmax(raw[legal]))]] = 1.0
    return policy


@register_trainer("escher")
class ESCHERTrainer(NeuralPolicyMixin, TreeTrainerBase):
    algo_name = "escher"

    def __init__(
        self,
        model: Any,
        rules: Optional[RuleConfig] = None,
        regret_model: Optional[dict[str, Any]] = None,
        value_net: Optional[list[int]] = None,
        value_traversals: int = 512,
        value_exploration: float = 0.1,
        value_batch_size: int = 256,
        value_batch_steps: int = 512,
        value_learning_rate: float = 1e-3,
        regret_traversals: int = 1024,
        regret_batch_size: int = 256,
        regret_batch_steps: int = 375,
        regret_learning_rate: float = 1e-3,
        avg_policy_batch_size: int = 256,
        avg_policy_batch_steps: int = 2500,
        avg_policy_learning_rate: float = 1e-3,
        memory_capacity: int = 100_000,
        max_nodes_per_traversal: int = 2_000_000,
        model_cfg: Optional[dict[str, Any]] = None,
        seed: Optional[int] = None,
        device: str = "cpu",
        max_total_steps: int = 0,
    ) -> None:
        super().__init__(rules, seed, device, max_nodes_per_traversal)
        if model.obs_view != "flat":
            raise ValueError(f"{self.algo_name} needs a flat-observation model such as flat_mlp")
        self.model = model.to(self.device)  # the average policy: the playable policy
        self.model_cfg = dict(model_cfg or {})
        if regret_model:
            from icecream_rl.experiments.pipeline import resolve_model_cfg

            self.regret_cfg = resolve_model_cfg(dict(regret_model), self.rules)
        else:
            self.regret_cfg = dict(self.model_cfg)
        self.value_layers = list(value_net or [256, 256])
        self.flat = get_obs_view("flat")
        self.cfg = dict(
            regret_model=regret_model, value_net=self.value_layers,
            value_traversals=value_traversals, value_exploration=value_exploration,
            value_batch_size=value_batch_size, value_batch_steps=value_batch_steps,
            value_learning_rate=value_learning_rate, regret_traversals=regret_traversals,
            regret_batch_size=regret_batch_size, regret_batch_steps=regret_batch_steps,
            regret_learning_rate=regret_learning_rate, avg_policy_batch_size=avg_policy_batch_size,
            avg_policy_batch_steps=avg_policy_batch_steps,
            avg_policy_learning_rate=avg_policy_learning_rate, memory_capacity=memory_capacity,
        )
        self.hparams = dict(self.cfg)
        c = self.cfg
        self.regret_nets = [build_model(self.regret_cfg).to(self.device) for _ in range(self.num_players)]
        self.value_nets = [mlp(HISTORY_DIM, self.value_layers, 1).to(self.device) for _ in range(self.num_players)]
        self.value_buffers = [Reservoir(c["memory_capacity"], self.rng) for _ in range(self.num_players)]
        self.regret_buffers = [Reservoir(c["memory_capacity"], self.rng) for _ in range(self.num_players)]
        self.avg_buffer = Reservoir(c["memory_capacity"], self.rng)
        self.t = 1
        self.last_losses: dict[str, float] = {}

    # ------------------------------------------------------------ helpers

    def _history(self, game: Game, player: int) -> np.ndarray:
        return np.concatenate([encode_privileged_state(game, seat=player), self.flat(game.infoset(player))]).astype(np.float32)

    def _policy(self, game: Game) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(obs, mask, regret-matched policy) for the player to move."""
        obs = self.flat(game.infoset())
        mask = game.legal_mask().astype(np.int64)
        net = self.regret_nets[game.current_player]
        net.eval()
        with torch.no_grad():
            raw = net(torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1), state=None,
                      mask=torch.ones((1, self.num_actions), dtype=torch.bool, device=self.device),
                      privileged=None).logits[0].cpu().numpy()
        return obs, mask, match_regret(raw, mask)

    def _child_values(self, game: Game, player: int, legal: np.ndarray) -> np.ndarray:
        hist = np.stack([self._history(self.child(game, a), player) for a in legal])
        net = self.value_nets[player]
        net.eval()
        with torch.no_grad():
            v = net(torch.as_tensor(hist, device=self.device)).squeeze(1).cpu().numpy()
        values = np.zeros(self.num_actions)
        values[legal] = v
        return values

    def _fit(self, net: nn.Module, opt: torch.optim.Optimizer, buf: Reservoir, batch: int, steps: int,
             loss_fn) -> Iterator[Any]:
        """A generator (pausing after each gradient step); returns the last loss."""
        epoch_steps = int(np.ceil(steps / EPOCHS))
        loss = torch.tensor(0.0)
        net.train()
        for _ in range(EPOCHS):
            for _ in range(epoch_steps):
                b = {k: torch.as_tensor(v, device=self.device) for k, v in buf.sample(batch).items()}
                loss = loss_fn(net, b)
                opt.zero_grad()
                loss.backward()
                opt.step()
                yield PAUSE
        net.eval()
        return float(loss.item())

    # ------------------------------------------------------------ phases

    def _value_traversal(self, player: int) -> None:
        game = self.new_game()
        eps = self.cfg["value_exploration"]
        trail: list[tuple[np.ndarray, float, np.ndarray]] = []
        while True:
            importance = 1.0
            returns = np.zeros(self.num_players)
            if game.is_terminal:
                returns = self.payoffs(game)
            else:
                _, mask, policy = self._policy(game)
                uniform = mask / mask.sum()
                sample = eps * uniform + (1 - eps) * policy
                a = int(self.rng.choice(self.num_actions, p=sample / sample.sum()))
                importance = policy[a] / sample[a]
            trail.append((self._history(game, player), importance, returns))
            if game.is_terminal:
                break
            self.step(game, a)
        value = np.zeros(self.num_players)
        for hist, imp, ret in reversed(trail):
            value = imp * (ret + value)
            self.value_buffers[player].add(state=hist, value=np.float32(value[player]))

    def _regret_traversal(self, player: int) -> None:
        game = self.new_game()
        while not game.is_terminal:
            obs, mask, policy = self._policy(game)
            if game.current_player == player:
                legal = np.flatnonzero(mask)
                values = self._child_values(game, player, legal)
                regret = (values - float(np.dot(policy, values))).astype(np.float32)
                self.regret_buffers[player].add(state=obs, regret=regret, mask=mask.astype(np.float32),
                                                t=np.float32(self.t))
                a = int(legal[int(self.rng.integers(0, len(legal)))])
            else:
                self.avg_buffer.add(state=obs, policy=policy.astype(np.float32), mask=mask.astype(bool),
                                    t=np.float32(self.t))
                a = int(self.rng.choice(self.num_actions, p=policy / policy.sum()))
            self.step(game, a)

    def _train_value(self, player: int) -> Iterator[Any]:
        c = self.cfg
        net = self.value_nets[player] = mlp(HISTORY_DIM, self.value_layers, 1).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=c["value_learning_rate"])

        def loss_fn(n, b):
            return torch.mean((n(b["state"]).squeeze(1) - b["value"]) ** 2)

        return (yield from self._fit(net, opt, self.value_buffers[player], c["value_batch_size"], c["value_batch_steps"], loss_fn))

    def _train_regret(self, player: int) -> Iterator[Any]:
        c = self.cfg
        net = self.regret_nets[player] = build_model(self.regret_cfg).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=c["regret_learning_rate"])
        T = float(self.t)

        def loss_fn(n, b):
            out = n(b["state"], state=None, mask=torch.ones_like(b["mask"], dtype=torch.bool),
                    privileged=None).logits
            w = (b["t"] / T).unsqueeze(-1)
            sq = (out - b["regret"]) ** 2 * w
            return torch.sum(sq * b["mask"]) / torch.sum(b["mask"])

        return (yield from self._fit(net, opt, self.regret_buffers[player], c["regret_batch_size"], c["regret_batch_steps"], loss_fn))

    def _train_avg_policy(self) -> Iterator[Any]:
        c = self.cfg
        opt = torch.optim.Adam(self.model.parameters(), lr=c["avg_policy_learning_rate"])
        T = float(self.t)

        def loss_fn(n, b):
            logits = n(b["state"], state=None, mask=b["mask"], privileged=None).logits
            ce = -(b["policy"] * F.log_softmax(logits, dim=-1)).sum(dim=-1)
            return torch.mean(ce * (b["t"] / T))

        return (yield from self._fit(self.model, opt, self.avg_buffer, c["avg_policy_batch_size"], c["avg_policy_batch_steps"], loss_fn))

    def _work(self) -> Iterator[Any]:
        c = self.cfg
        while True:
            for player in range(self.num_players):
                self.value_buffers[player].clear()  # value data is on-policy: regathered each time
                for _ in range(c["value_traversals"]):
                    self.begin_traversal()
                    self._value_traversal(player)
                    yield self.end_traversal()
                if len(self.value_buffers[player]):
                    self.last_losses[f"p{player}_value_loss"] = yield from self._train_value(player)
                for _ in range(c["regret_traversals"]):
                    self.begin_traversal()
                    self._regret_traversal(player)
                    yield self.end_traversal()
                if len(self.regret_buffers[player]):  # empty if p never got to move
                    self.last_losses[f"p{player}_regret_loss"] = yield from self._train_regret(player)
            if len(self.avg_buffer):
                self.last_losses["policy_loss"] = yield from self._train_avg_policy()
            self.t += 1
            self.iteration += 1
            yield ITERATION_DONE

    def metrics(self) -> dict[str, float]:
        return {"loss": self.last_losses.get("policy_loss", 0.0), "iteration": float(self.iteration),
                "samples": float(len(self.avg_buffer)), "steps": float(self.total_steps), **self.last_losses}

    # -------------------------------------------------------- checkpoints

    def save_checkpoint(self, path: str):
        manifest = self._net_manifest(self.hparams)
        self._write(path, {
            "manifest": manifest.to_dict(),
            "model_state_dict": self.model.state_dict(),
            "regret_state_dicts": [n.state_dict() for n in self.regret_nets],
            "regret_model_cfg": self.regret_cfg,
            "value_state_dicts": [n.state_dict() for n in self.value_nets],
            "t": self.t,
        })
        return manifest

    def load_checkpoint(self, path: str) -> None:
        ckpt = self._read(path)
        self.model.load_state_dict(ckpt["model_state_dict"])
        for n, sd in zip(self.regret_nets, ckpt["regret_state_dicts"]):
            n.load_state_dict(sd)
        for n, sd in zip(self.value_nets, ckpt["value_state_dicts"]):
            n.load_state_dict(sd)
        self.t = int(ckpt.get("t", self.t))
