"""Vectorized BatchGame engine stepping multiple games in parallel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from icecream._core.actions import ActionLayout
from icecream._core.config import RuleConfig
from icecream._core.engine import Game, StepResult
from icecream._core.events import PublicEvent
from icecream.infoset import InfoSet


@dataclass
class BatchStep:
    dones: np.ndarray  # bool [N]
    returns: np.ndarray  # float32 [N, P]
    events: list[list[PublicEvent]]


@dataclass
class BatchInfoSet:
    """Vectorized struct of arrays representing batched observations."""

    infosets: list[InfoSet]
    seat: np.ndarray  # int32 [N]
    phase: np.ndarray  # int32 [N]
    drawn: np.ndarray  # int32 [N]
    discard_top: np.ndarray  # int32 [N]
    known: np.ndarray  # int8 [N, P, S]
    peeked_by: np.ndarray  # bool [N, P, S, P]
    discard_counts: np.ndarray  # int8 [N, 13]
    draw_pile_size: np.ndarray  # int32 [N]
    turn: np.ndarray  # int32 [N]


class BatchGame:
    """Runs N parallel games, stepping them together with array inputs/outputs."""

    def __init__(
        self,
        n: int,
        rules: RuleConfig | None = None,
        auto_reset: bool = True,
        seed: int | None = None,
    ) -> None:
        self.n = n
        self.rules = rules if rules is not None else RuleConfig()
        self.auto_reset = auto_reset
        self.layout = ActionLayout(self.rules.num_players, self.rules.max_slots)
        self.games = [Game(self.rules) for _ in range(n)]
        # seed=None draws fresh OS entropy; pass an int for reproducible deals.
        self._rng = np.random.default_rng(seed)
        # The seed each game was last reset with (a game replays from its seed and actions).
        self.seeds = np.zeros(n, dtype=np.int64)

    def reset(self, seeds: np.ndarray | None = None) -> None:
        """Reset all N games."""
        if seeds is None:
            seeds = self._rng.integers(0, 2**31 - 1, size=self.n)
        for i, g in enumerate(self.games):
            g.reset(int(seeds[i]))
            self.seeds[i] = int(seeds[i])

    def current_players(self) -> np.ndarray:
        """Return seat index to act for each of the N games. [N] int32."""
        return np.array([g.current_player for g in self.games], dtype=np.int32)

    def legal_masks(self) -> np.ndarray:
        """Return boolean legal action mask for each game. [N, A] bool."""
        masks = np.empty((self.n, self.layout.total_actions), dtype=bool)
        for i, g in enumerate(self.games):
            masks[i] = g.legal_mask()
        return masks

    def infosets(self) -> list[InfoSet]:
        """Return list of InfoSet for current player in each game."""
        return [g.infoset() for g in self.games]

    def batch_infoset(self) -> BatchInfoSet:
        """Return vectorized struct of arrays for all N games."""
        infos = self.infosets()
        p = self.rules.num_players
        s = self.rules.max_slots

        seat_arr = np.array([info.seat for info in infos], dtype=np.int32)
        phase_arr = np.array([info.phase for info in infos], dtype=np.int32)
        drawn_arr = np.array([info.drawn for info in infos], dtype=np.int32)
        discard_arr = np.array([info.discard_top for info in infos], dtype=np.int32)
        known_arr = np.stack([info.known for info in infos], axis=0)
        peeked_arr = np.stack([info.peeked_by for info in infos], axis=0)
        counts_arr = np.stack([info.discard_counts for info in infos], axis=0)
        pile_arr = np.array([info.draw_pile_size for info in infos], dtype=np.int32)
        turn_arr = np.array([info.turn for info in infos], dtype=np.int32)

        return BatchInfoSet(
            infosets=infos,
            seat=seat_arr,
            phase=phase_arr,
            drawn=drawn_arr,
            discard_top=discard_arr,
            known=known_arr,
            peeked_by=peeked_arr,
            discard_counts=counts_arr,
            draw_pile_size=pile_arr,
            turn=turn_arr,
        )

    def step(self, actions: np.ndarray) -> BatchStep:
        """Step all N games with the provided action array [N]."""
        dones = np.zeros(self.n, dtype=bool)
        returns = np.zeros((self.n, self.rules.num_players), dtype=np.float32)
        all_events: list[list[PublicEvent]] = []

        for i in range(self.n):
            g = self.games[i]
            res: StepResult = g.step(int(actions[i]))
            dones[i] = res.done
            all_events.append(res.events)
            if res.done:
                returns[i] = res.returns
                if self.auto_reset:
                    next_seed = int(self._rng.integers(0, 2**31 - 1))
                    g.reset(next_seed)
                    self.seeds[i] = next_seed

        return BatchStep(dones=dones, returns=returns, events=all_events)

    def returns(self) -> np.ndarray:
        """Return returns array [N, P]."""
        ret = np.zeros((self.n, self.rules.num_players), dtype=np.float32)
        for i, g in enumerate(self.games):
            ret[i] = g.returns()
        return ret
