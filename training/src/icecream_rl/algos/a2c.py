"""A2C (synchronous Advantage Actor-Critic).

Shares everything with :class:`PPOTrainer` (rollouts, GAE advantages, value
and entropy terms, belief auxiliary loss, league opponents, checkpoints) except
the policy objective: the plain policy gradient ``-log pi(a|s) * A`` instead of
PPO's clipped ratio, one gradient step per rollout, and an unclipped value loss.

Reference: Mnih et al., "Asynchronous Methods for Deep Reinforcement
Learning", ICML 2016 (A2C is its synchronous variant).
"""

from __future__ import annotations

from typing import Any

import torch

from icecream_rl.algos.ppo import PPOTrainer
from icecream_rl.algos.registry import register_trainer


@register_trainer("a2c")
class A2CTrainer(PPOTrainer):
    """Advantage actor-critic on the PPO rollout machinery."""

    algo_name = "a2c"

    def __init__(
        self,
        *args: Any,
        epochs: int = 1,
        clip_val_loss: bool = False,
        num_minibatches: int = 1,
        target_kl: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            *args,
            epochs=epochs,
            clip_val_loss=clip_val_loss,
            num_minibatches=num_minibatches,
            target_kl=target_kl,
            **kwargs,
        )

    def _policy_loss(
        self, new_logprobs: torch.Tensor, old_logprobs: torch.Tensor, adv: torch.Tensor
    ) -> torch.Tensor:
        return -(new_logprobs * adv).mean()
