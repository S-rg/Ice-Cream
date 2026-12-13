"""Universal Agent contract and capabilities specification."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Optional
import numpy as np

from icecream import ActionLayout, Determinizer, InfoSet, PublicEvent, RuleConfig


@dataclass(frozen=True)
class AgentCaps:
    obs_view: str = "tokens"
    players: tuple[int, ...] = (2, 3, 4)
    stateful: bool = False
    batched: bool = False
    stochastic: bool = True
    needs_simulator: bool = False
    time_budget_ms: Optional[int] = None


@dataclass
class DecisionContext:
    phase: int
    layout: ActionLayout
    rng: np.random.Generator
    rules: RuleConfig
    determinizer: Optional[Determinizer] = None


class Agent(ABC):
    """Universal agent interface structurally satisfying icecream.Player."""

    caps: ClassVar[AgentCaps] = AgentCaps()

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        """Called at start of a game to clear memory and set seed."""
        self.seat = seat
        self.rules = rules
        self.rng = np.random.default_rng(seed)
        self.layout = ActionLayout(rules.num_players, rules.max_slots)

    @abstractmethod
    def act(self, obs: Any, mask: np.ndarray, ctx: DecisionContext) -> int:
        """Choose a legal action index."""
        ...

    def observe(self, event: PublicEvent) -> None:
        """Optional: track public events."""
        pass

    # Compatibility method for icecream.Player protocol:
    def act_player(self, infoset: InfoSet, mask: np.ndarray) -> int:
        from icecream_rl.obs.registry import get_obs_view

        view_fn = get_obs_view(self.caps.obs_view)
        obs = view_fn(infoset)
        det = (
            Determinizer(infoset, self.rules)
            if self.caps.needs_simulator
            else None
        )
        ctx = DecisionContext(
            phase=infoset.phase,
            layout=self.layout,
            rng=self.rng,
            rules=self.rules,
            determinizer=det,
        )
        return self.act(obs, mask, ctx)


class BatchedAgent(Agent):
    """Agent capable of vectorized action selection over batches."""

    caps: ClassVar[AgentCaps] = AgentCaps(batched=True)

    @abstractmethod
    def act_batch(
        self, obs_batch: Any, masks: np.ndarray, seats: np.ndarray | None = None
    ) -> np.ndarray:
        """Select actions for a batch of games: returns [B] int32."""
        ...
