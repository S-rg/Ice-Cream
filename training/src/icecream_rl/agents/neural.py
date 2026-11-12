"""NeuralAgent: wraps any PolicyNet to fulfill universal Agent and BatchedAgent contracts."""

from __future__ import annotations

from typing import Any, Optional
import numpy as np
import torch

from icecream import ActionLayout, InfoSet, RuleConfig
from icecream_rl.agents.base import AgentCaps, BatchedAgent, DecisionContext
from icecream_rl.agents.registry import register_agent
from icecream_rl.models.base import PolicyNet, PolicyOutput
from icecream_rl.models.registry import build_model
from icecream_rl.obs.registry import get_obs_view


@register_agent("neural")
class NeuralAgent(BatchedAgent):
    """Adapts any PolicyNet into an Agent, managing recurrent states and batched inference."""

    def __init__(
        self,
        model: PolicyNet | str | dict[str, Any],
        temperature: float = 0.0,
        device: str = "cpu",
        **model_kwargs: Any,
    ) -> None:
        if isinstance(model, (str, dict)):
            self.model: PolicyNet = build_model(model, **model_kwargs)
        else:
            self.model = model

        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

        self.temperature = temperature
        self.hidden_state: Optional[torch.Tensor] = None

        self.caps = AgentCaps(
            obs_view=self.model.obs_view,
            stateful=True,
            # act_batch carries no per-environment recurrent state, so it is
            # only offered for feed-forward models.
            batched=self.model.initial_state(1) is None,
            stochastic=(temperature > 0.0),
        )

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        super().reset(seat, rules, seed)
        self.hidden_state = self.model.initial_state(1, device=self.device)

    def act(self, obs: Any, mask: np.ndarray, ctx: DecisionContext) -> int:
        mask_t = torch.from_numpy(mask).bool().unsqueeze(0).to(self.device)

        # Ensure obs is formatted for tensor input
        if self.model.obs_view == "flat" and not isinstance(obs, torch.Tensor):
            obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        elif self.model.obs_view == "tokens":
            obs_t = obs.to(self.device)
        else:
            obs_t = obs

        with torch.no_grad():
            out: PolicyOutput = self.model(
                obs_t, self.hidden_state, mask_t, privileged=None
            )
            self.hidden_state = out.state
            logits = out.logits[0].cpu().numpy()

        legal = np.flatnonzero(mask)
        if len(legal) == 0:
            raise RuntimeError("No legal actions in mask")

        if self.temperature <= 0.0:
            # Deterministic / greedy
            best_legal = legal[np.argmax(logits[legal])]
            return int(best_legal)
        else:
            # Categorical sample
            probs = np.exp((logits[legal] - np.max(logits[legal])) / self.temperature)
            probs = probs / np.sum(probs)
            return int(self.rng.choice(legal, p=probs))

    def act_batch(
        self, obs_batch: Any, masks: np.ndarray, seats: np.ndarray | None = None
    ) -> np.ndarray:
        if not self.caps.batched:
            raise RuntimeError(
                "act_batch is only supported for feed-forward models; a recurrent "
                "model needs one hidden state per game, so call act() per game"
            )
        B = masks.shape[0]
        masks_t = torch.from_numpy(masks).bool().to(self.device)

        if self.model.obs_view == "flat" and not isinstance(obs_batch, torch.Tensor):
            obs_t = torch.from_numpy(obs_batch).float().to(self.device)
        elif self.model.obs_view == "tokens":
            obs_t = obs_batch.to(self.device)
        else:
            obs_t = obs_batch

        with torch.no_grad():
            out: PolicyOutput = self.model(obs_t, None, masks_t, privileged=None)
            logits = out.logits.cpu().numpy()

        actions = np.zeros(B, dtype=np.int32)
        for i in range(B):
            legal = np.flatnonzero(masks[i])
            if len(legal) == 0:
                actions[i] = 0
            elif self.temperature <= 0.0:
                actions[i] = legal[np.argmax(logits[i, legal])]
            else:
                p = np.exp((logits[i, legal] - np.max(logits[i, legal])) / self.temperature)
                p = p / np.sum(p)
                actions[i] = self.rng.choice(legal, p=p)

        return actions
