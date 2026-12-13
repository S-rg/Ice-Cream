"""All-actions policy gradients: QPG, RPG, RMPG and NeuRD.

Adapted from OpenSpiel's ``open_spiel/python/pytorch/policy_gradient.py`` and
``open_spiel/python/pytorch/losses/rl_losses.py``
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

The four algorithms share an actor (the policy) and a critic that estimates
Q(s, a) for *every* action, and differ only in the policy loss, with
``baseline = sum_a pi(a) Q(a)``:

* ``qpg``   Q-based policy gradient (Mean Actor-Critic): ``-sum_a pi(a) (Q(a) - baseline)``
* ``rpg``   regret policy gradient: ``sum_a relu(Q(a) - baseline)``
* ``rm``    regret-matching policy gradient: ``-sum_a pi(a) relu(Q(a) - baseline)``
* ``neurd`` Neural Replicator Dynamics: ``-sum_a y(a) [Q(a) - baseline]``, with
  ``y`` the mean-centred logits and the advantage thresholded where the logits
  are already beyond +/-2 (``thresholded``).

Kept from OpenSpiel: the losses above, written as in ``rl_losses``; the critic
regressed (MSE) onto the Monte-Carlo return of the action taken; learning on a
dataset of whole episodes, one critic step once ``batch_size`` decisions have
been gathered and one policy step every ``num_critic_before_pi`` critic steps,
after which the dataset is cleared; ``additional_discount_factor``; separate
critic and policy learning rates with SGD or Adam; optional gradient-norm
clipping; one learner per player.

Changed:

* Illegal actions are masked. OpenSpiel's losses run over every action (its
  code has a ``TODO: illegal action handling``); in Ice Cream most of the
  action space is illegal in any one position, so the policy, the baseline,
  the advantages and NeuRD's logit centring use legal actions only.
* Entropy is a bonus (subtracted from the loss). OpenSpiel's PyTorch losses add
  ``entropy_cost * entropy`` to a loss that is minimised, which lowers entropy.
* The actor and the critic are two networks from this library's model zoo
  (the critic is any flat model, its policy head read as Q-values, like the
  DQN), rather than two heads on one MLP torso; ``critic_model`` picks its
  architecture, by default the actor's.
* Episodes come from the shared per-seat collector (so the trainers also play
  in the population league), the return of every decision is the seat's final
  reward ``(mean opponent score - own score) / 10``, and checkpoints use this
  library's format.

Reference: Srinivasan et al., "Actor-Critic Policy Optimization in Partially
Observable Multiagent Environments", NeurIPS 2018 (QPG, RPG, RMPG); Hennes et
al., "Neural Replicator Dynamics", AAMAS 2020 (NeuRD).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from icecream import RuleConfig
from icecream_rl.algos.dqn import masked_logits
from icecream_rl.algos.registry import register_trainer
from icecream_rl.algos.seat_base import SeatTrainerBase
from icecream_rl.models.registry import build_model
from icecream_rl.rollout.multiseat import SeatTransition

PG_LOSSES = ("qpg", "rpg", "rm", "neurd")


def thresholded(logits: torch.Tensor, regrets: torch.Tensor, threshold: float = 2.0) -> torch.Tensor:
    """Zero out ``regrets`` where ``logits`` are already too negative or too large."""
    can_decrease = logits.gt(-threshold).float()
    can_increase = logits.lt(threshold).float()
    return can_decrease * regrets.clamp(max=0.0) + can_increase * regrets.clamp(min=0.0)


def pg_policy_loss(
    loss: str,
    policy_logits: torch.Tensor,
    action_values: torch.Tensor,
    legal: torch.Tensor,
    entropy_cost: float,
) -> torch.Tensor:
    """The batch policy loss of ``loss`` over legal actions only.

    ``policy_logits`` are the actor's logits with illegal actions at -1e9;
    ``action_values`` the critic's Q-values; ``legal`` a float mask.
    """
    policy = F.softmax(policy_logits, dim=1)
    q = action_values.detach() * legal
    baseline = torch.sum(policy * q, dim=1)  # gradients flow through pi only
    adv = (q - baseline.unsqueeze(1)) * legal

    if loss == "qpg":
        per_state = torch.sum(-policy * adv.detach(), dim=1)
    elif loss == "rm":
        per_state = torch.sum(-policy * F.relu(adv).detach(), dim=1)
    elif loss == "rpg":
        per_state = torch.sum(F.relu(adv), dim=1)
    elif loss == "neurd":
        n_legal = legal.sum(dim=1, keepdim=True).clamp(min=1.0)
        raw = policy_logits * legal  # illegal logits dropped before centring
        centred = (raw - raw.sum(dim=1, keepdim=True) / n_legal) * legal
        adv_t = thresholded(centred, adv) * legal
        per_state = torch.sum(-centred * adv_t.detach(), dim=1)
    else:
        raise ValueError(f"unknown policy-gradient loss {loss!r}; choose from {PG_LOSSES}")

    total = per_state.mean()
    if entropy_cost:
        log_p = F.log_softmax(policy_logits, dim=1)
        entropy = -(policy * log_p * legal).sum(dim=1).mean()
        total = total - entropy_cost * entropy
    return total


class PolicyGradientTrainer(SeatTrainerBase):
    """QPG / RPG / RMPG / NeuRD with a Q-critic, one learner per seat by default."""

    loss_name = "qpg"
    eval_temperature = 1.0  # the policy is a mixed strategy; sample from it

    def __init__(
        self,
        model: Any,
        rules: Optional[RuleConfig] = None,
        shared_policy: bool = False,
        num_envs: int = 16,
        rollout_steps: int = 32,
        batch_size: int = 16,
        critic_learning_rate: float = 0.01,
        pi_learning_rate: float = 0.001,
        entropy_cost: float = 0.01,
        num_critic_before_pi: int = 8,
        additional_discount_factor: float = 1.0,
        max_global_gradient_norm: Optional[float] = None,
        optimizer_str: str = "sgd",
        critic_model: Optional[dict[str, Any]] = None,
        device: str = "cpu",
        model_cfg: Optional[dict[str, Any]] = None,
        seat_model_cfgs: Optional[Sequence[dict[str, Any]]] = None,
        max_total_steps: int = 100_000,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            model, rules, shared_policy, num_envs, rollout_steps, device,
            model_cfg, seat_model_cfgs, max_total_steps, seed,
        )
        if optimizer_str not in ("sgd", "adam"):
            raise ValueError("optimizer_str must be 'sgd' or 'adam'")
        self.algo_name = self.loss_name
        self.rng = np.random.default_rng(seed)
        self.batch_size = batch_size
        self.entropy_cost = entropy_cost
        self.num_critic_before_pi = max(1, num_critic_before_pi)
        self.extra_discount = additional_discount_factor
        self.max_grad_norm = max_global_gradient_norm
        self.hparams = dict(
            batch_size=batch_size, critic_learning_rate=critic_learning_rate,
            pi_learning_rate=pi_learning_rate, entropy_cost=entropy_cost,
            num_critic_before_pi=num_critic_before_pi,
            additional_discount_factor=additional_discount_factor,
            max_global_gradient_norm=max_global_gradient_norm, optimizer_str=optimizer_str,
            critic_model=critic_model, num_envs=num_envs, rollout_steps=rollout_steps,
        )

        if critic_model:
            from icecream_rl.experiments.pipeline import resolve_model_cfg

            c_cfgs = [resolve_model_cfg(dict(critic_model), self.rules)] * self.num_learners
        else:
            base = self.seat_model_cfgs or [self.model_cfg] * self.num_learners
            c_cfgs = [dict(c) for c in base[: self.num_learners]]
        self.critic_model_cfgs = c_cfgs
        self.critics = [build_model(c).to(self.device) for c in c_cfgs]
        opt = torch.optim.Adam if optimizer_str == "adam" else torch.optim.SGD
        self.pi_optimizers = [opt(m.parameters(), lr=pi_learning_rate) for m in self.models]
        self.critic_optimizers = [opt(c.parameters(), lr=critic_learning_rate) for c in self.critics]

        self._episode: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, int, float]]] = {}
        self._dataset: list[list[tuple[np.ndarray, np.ndarray, int, float]]] = [[] for _ in self.models]
        self.num_learn_steps = [0] * self.num_learners

    # ------------------------------------------------------------ acting

    def _act(self, seat: int, obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        m = self.models[self.learner_of(seat)]
        m.eval()
        with torch.no_grad():
            probs = F.softmax(masked_logits(m, obs, masks, self.device), dim=-1).cpu().numpy()
        actions = np.zeros(len(obs), dtype=np.int64)
        for k, p in enumerate(probs):
            legal = np.flatnonzero(masks[k])
            pl = p[legal]
            pl = pl / pl.sum() if pl.sum() > 0 else np.full(len(legal), 1.0 / len(legal))
            actions[k] = legal[int(self.rng.choice(len(legal), p=pl))]
        return actions

    # -------------------------------------------------- learner interface

    def begin_collect(self) -> None:
        self._critic_losses: list[list[float]] = [[] for _ in self.models]
        self._pi_losses: list[list[float]] = [[] for _ in self.models]

    def policy_fn(self, seat, idxs, obs, masks, infos):
        return self._act(seat, obs, masks), None

    def emit(self, t: SeatTransition) -> None:
        key = (t.env, t.seat)
        self._episode.setdefault(key, []).append((t.obs, t.mask, int(t.action), float(t.reward)))
        if not t.done:
            return
        episode = self._episode.pop(key)
        rewards = [r for *_, r in episode]
        returns = list(rewards)
        for i in reversed(range(len(rewards) - 1)):  # discount 1 between own decisions
            returns[i] = rewards[i] + returns[i + 1] * self.extra_discount
        k = self.learner_of(t.seat)
        self._dataset[k].extend(
            (o, m, a, float(g)) for (o, m, a, _), g in zip(episode, returns)
        )
        if len(self._dataset[k]) >= self.batch_size:
            self._learn(k)

    def bind_envs(self, num_envs: int, game_of: Any = None) -> None:
        self._episode = {}  # unfinished games belong to the previous collector

    def end_collect(self) -> dict[str, float]:
        c = [x for ls in self._critic_losses for x in ls]
        p = [x for ls in self._pi_losses for x in ls]
        metrics: dict[str, float] = {
            "loss": float(np.mean(p)) if p else 0.0,
            "policy_loss": float(np.mean(p)) if p else 0.0,
            "value_loss": float(np.mean(c)) if c else 0.0,
            "lr": self.pi_optimizers[0].param_groups[0]["lr"],
            "steps": float(self.total_steps),
        }
        for k in range(len(self.models)):
            metrics[f"p{k}_samples"] = float(len(self._dataset[k]))
        metrics.update(self.seat_reward_metrics())
        return metrics

    # ------------------------------------------------------------ learning

    def _step(self, model: nn.Module, opt: torch.optim.Optimizer, loss: torch.Tensor) -> None:
        opt.zero_grad()
        loss.backward()
        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
        opt.step()

    def _learn(self, k: int) -> None:
        data = self._dataset[k]
        obs = torch.as_tensor(np.stack([d[0] for d in data]), dtype=torch.float32, device=self.device)
        masks = np.stack([d[1] for d in data])
        legal = torch.as_tensor(masks, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor([d[2] for d in data], dtype=torch.long, device=self.device)
        returns = torch.as_tensor([d[3] for d in data], dtype=torch.float32, device=self.device)
        all_true = np.ones_like(masks, dtype=bool)

        critic = self.critics[k]
        critic.train()
        q = masked_logits(critic, obs, all_true, self.device)
        critic_loss = F.mse_loss(q.gather(1, actions.unsqueeze(1)).squeeze(1), returns)
        self._step(critic, self.critic_optimizers[k], critic_loss)
        critic.eval()
        self._critic_losses[k].append(float(critic_loss.item()))
        self.num_learn_steps[k] += 1

        if self.num_learn_steps[k] % self.num_critic_before_pi == 0:
            actor = self.models[k]
            actor.train()
            logits = masked_logits(actor, obs, masks, self.device)
            with torch.no_grad():
                q_values = masked_logits(critic, obs, all_true, self.device)
            pi_loss = pg_policy_loss(self.loss_name, logits, q_values, legal, self.entropy_cost)
            self._step(actor, self.pi_optimizers[k], pi_loss)
            actor.eval()
            self._pi_losses[k].append(float(pi_loss.item()))
        self._dataset[k] = []

    # --------------------------------------------------------- checkpoints

    def save_checkpoint(self, path: str):
        return self._save(path, self.hparams, {
            "critics_state_dict": [c.state_dict() for c in self.critics],
            "critic_model_cfgs": self.critic_model_cfgs,
            "pi_optimizers": [o.state_dict() for o in self.pi_optimizers],
            "critic_optimizers": [o.state_dict() for o in self.critic_optimizers],
            "num_learn_steps": list(self.num_learn_steps),
        })

    def load_checkpoint(self, path: str) -> None:
        ckpt = self._load(path)
        for c, sd in zip(self.critics, ckpt["critics_state_dict"]):
            c.load_state_dict(sd)
        for o, sd in zip(self.pi_optimizers, ckpt["pi_optimizers"]):
            o.load_state_dict(sd)
        for o, sd in zip(self.critic_optimizers, ckpt["critic_optimizers"]):
            o.load_state_dict(sd)
        self.num_learn_steps = list(ckpt.get("num_learn_steps", self.num_learn_steps))


@register_trainer("qpg")
class QPGTrainer(PolicyGradientTrainer):
    loss_name = algo_name = "qpg"


@register_trainer("rpg")
class RPGTrainer(PolicyGradientTrainer):
    loss_name = algo_name = "rpg"


@register_trainer("rm")
class RMPGTrainer(PolicyGradientTrainer):
    loss_name = algo_name = "rm"


@register_trainer("neurd")
class NeuRDTrainer(PolicyGradientTrainer):
    loss_name = algo_name = "neurd"
