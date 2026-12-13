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
  code has a ``TODO: illegal action handling``); here the policy, the baseline,
  the advantages and NeuRD's logit centring use legal actions only.
* Entropy is a bonus (subtracted from the loss). OpenSpiel's PyTorch losses add
  ``entropy_cost * entropy`` to a loss that is minimised, which lowers entropy.
* The actor and the critic are networks built from the model config. By default
  the critic is a separate network (``critic_model``, the actor's architecture
  unless given; its ``q`` head, or its actor logits, read as Q-values).
  ``critic_model: shared`` instead uses a ``q`` critic head on the actor's own
  network (configure ``model.critic.heads: [{type: q}]``), as in OpenSpiel's
  two heads on one torso.
* Episodes come from the shared multi-seat collector (so the trainers also play
  against any opponents and in the population league), the return of every
  decision is the player's final return, and checkpoints use this library's format.

Reference: Srinivasan et al., "Actor-Critic Policy Optimization in Partially
Observable Multiagent Environments", NeurIPS 2018 (QPG, RPG, RMPG); Hennes et
al., "Neural Replicator Dynamics", AAMAS 2020 (NeuRD).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.algos.seat_base import SeatLearner, q_values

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


class PolicyGradientTrainer(SeatLearner):
    """QPG / RPG / RMPG / NeuRD with a Q-critic, one learner per seat by default."""

    uses_live_games = False

    loss_name = "qpg"
    eval_temperature = 1.0
    default_model = {"critic": None}

    def __init__(self, make_game, batch_size: int = 16, critic_learning_rate: float = 0.01,
                 pi_learning_rate: float = 0.001, entropy_cost: float = 0.01, num_critic_before_pi: int = 8,
                 additional_discount_factor: float = 1.0, max_global_gradient_norm: Optional[float] = None,
                 optimizer_str: str = "sgd", critic_model: Optional[dict[str, Any] | str] = None, **kw: Any) -> None:
        if critic_model == "shared":
            m = dict(kw.get("model") or {})
            m.setdefault("critic", {"encoder": "shared", "heads": [{"type": "q"}]})
            kw["model"] = m
        super().__init__(make_game, **kw)
        if optimizer_str not in ("sgd", "adam"):
            raise ValueError("optimizer_str must be 'sgd' or 'adam'")
        self.batch_size = int(batch_size)
        self.entropy_cost = float(entropy_cost)
        self.num_critic_before_pi = max(1, int(num_critic_before_pi))
        self.extra_discount = float(additional_discount_factor)
        self.max_grad_norm = max_global_gradient_norm
        self._hp = dict(batch_size=batch_size, critic_learning_rate=critic_learning_rate,
                        pi_learning_rate=pi_learning_rate, entropy_cost=entropy_cost,
                        num_critic_before_pi=num_critic_before_pi, additional_discount_factor=additional_discount_factor,
                        optimizer_str=optimizer_str, critic_model=critic_model)
        self.shared_critic = critic_model == "shared"
        if self.shared_critic:
            if any("q" not in getattr(m, "critic_kinds", []) for m in self.models):
                raise ValueError("critic_model: shared needs a q critic head on the model")
            self.critics = self.models
        else:
            cfg = dict(critic_model) if critic_model else None
            self.critics = [c.to(self.device) for c in self.build_policy_models(cfg)]
        opt = torch.optim.Adam if optimizer_str == "adam" else torch.optim.SGD
        self.pi_optimizers = [opt(m.parameters(), lr=pi_learning_rate) for m in self.models]
        self.critic_optimizers = [opt(c.parameters(), lr=critic_learning_rate) for c in self.critics]
        self._episode: dict[tuple[int, int], list[tuple[Any, np.ndarray, int, float]]] = {}
        self._dataset: list[list[tuple[Any, np.ndarray, int, float]]] = [[] for _ in self.models]
        self.num_learn_steps = [0] * self.num_learners
        self.finish_init()

    @property
    def algo_name(self) -> str:  # type: ignore[override]
        return self.loss_name

    def bind_envs(self, num_envs: int) -> None:
        self._episode = {}

    def begin_collect(self) -> None:
        self._critic_losses: list[float] = []
        self._pi_losses: list[float] = []

    def policy_fn(self, seat, idxs, obs, masks, ctx):
        m = self.models[self.learner_of(seat)]
        m.eval()
        o, mk = self.batch(obs, masks)
        with torch.no_grad():
            return self.sample_policy(m(o, None, mk).logits), None

    def emit(self, t) -> None:
        key = (t.env, t.seat)
        self._episode.setdefault(key, []).append((t.obs, t.mask, int(t.action), self.reward(t)))
        if not t.done:
            return
        episode = self._episode.pop(key)
        returns = [r for *_, r in episode]
        for i in reversed(range(len(returns) - 1)):
            returns[i] = returns[i] + returns[i + 1] * self.extra_discount
        k = self.learner_of(t.seat)
        self._dataset[k].extend((o, m, a, float(g)) for (o, m, a, _), g in zip(episode, returns))
        if len(self._dataset[k]) >= self.batch_size:
            self._learn(k)

    def end_collect(self) -> dict[str, float]:
        return {"policy_loss": float(np.mean(self._pi_losses)) if self._pi_losses else 0.0,
                "value_loss": float(np.mean(self._critic_losses)) if self._critic_losses else 0.0,
                "steps": float(self.total_steps)}

    def _step(self, model: nn.Module, opt, loss) -> None:
        opt.zero_grad()
        loss.backward()
        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
        opt.step()

    def _learn(self, k: int) -> None:
        data = self._dataset[k]
        masks_np = np.stack([d[1] for d in data])
        obs, masks = self.batch([d[0] for d in data], masks_np)
        legal = masks.float()
        all_true = torch.ones_like(masks)
        actions = torch.as_tensor([d[2] for d in data], dtype=torch.long, device=self.device)
        returns = torch.as_tensor([d[3] for d in data], dtype=torch.float32, device=self.device)
        critic = self.critics[k]
        critic.train()
        q = q_values(critic, obs, all_true, masked=False)
        critic_loss = F.mse_loss(q.gather(1, actions[:, None]).squeeze(1), returns)
        self._step(critic, self.critic_optimizers[k], critic_loss)
        self._critic_losses.append(float(critic_loss.item()))
        self.num_learn_steps[k] += 1
        if self.num_learn_steps[k] % self.num_critic_before_pi == 0:
            actor = self.models[k]
            actor.train()
            logits = actor(obs, None, masks).logits
            with torch.no_grad():
                qv = q_values(critic, obs, all_true, masked=False)
            pi_loss = pg_policy_loss(self.loss_name, logits, qv, legal, self.entropy_cost)
            self._step(actor, self.pi_optimizers[k], pi_loss)
            self._pi_losses.append(float(pi_loss.item()))
        for m in (critic, self.models[k]):
            m.eval()
        self._dataset[k] = []

    def trainer_state(self):
        return {"critics": [] if self.shared_critic else [c.state_dict() for c in self.critics],
                "pi_optimizers": [o.state_dict() for o in self.pi_optimizers],
                "critic_optimizers": [o.state_dict() for o in self.critic_optimizers],
                "num_learn_steps": list(self.num_learn_steps)}

    def load_trainer_state(self, state, policies):
        super().load_trainer_state(state, policies)
        for c, sd in zip(self.critics, state.get("critics", [])):
            c.load_state_dict(sd)
        for o, sd in zip(self.pi_optimizers, state.get("pi_optimizers", [])):
            o.load_state_dict(sd)
        for o, sd in zip(self.critic_optimizers, state.get("critic_optimizers", [])):
            o.load_state_dict(sd)
        self.num_learn_steps = list(state.get("num_learn_steps", self.num_learn_steps))

    def hparams(self):
        return {**super().hparams(), **self._hp}


@register_trainer("qpg")
class QPGTrainer(PolicyGradientTrainer):
    loss_name = "qpg"


@register_trainer("rpg")
class RPGTrainer(PolicyGradientTrainer):
    loss_name = "rpg"


@register_trainer("rm")
class RMPGTrainer(PolicyGradientTrainer):
    loss_name = "rm"


@register_trainer("neurd")
class NeuRDTrainer(PolicyGradientTrainer):
    loss_name = "neurd"
