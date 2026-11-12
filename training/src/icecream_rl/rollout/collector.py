"""Trajectory collection and GAE advantage estimation for recurrent PPO."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import numpy as np
import torch

from icecream_rl.obs.tokens import TokensBatch


@dataclass
class Transition:
    obs: Any
    mask: np.ndarray
    action: int
    logprob: float
    value: float
    reward: float
    done: bool
    state: Optional[np.ndarray] = None
    belief_target: Optional[np.ndarray] = None
    privileged: Optional[np.ndarray] = None
    env_idx: Optional[int] = None
    """Index of the vectorized environment this transition came from.

    A single buffer interleaves transitions from ``num_envs`` concurrent games,
    so GAE must not bootstrap from the chronologically-next transition unless it
    belongs to the same environment. ``compute_gae`` uses this field to group
    transitions when it is populated, and falls back to flat sequential
    behaviour when it is ``None``.
    """


class TrajectoryBuffer:
    """Stores transitions and computes GAE advantages."""

    def __init__(self, gamma: float = 1.0, gae_lambda: float = 0.95) -> None:
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.transitions: list[Transition] = []
        # Open (non-terminal) trajectory tails held back by hold_open_tails():
        # they are learned from in the next rollout, once what follows is known.
        self._held: list[Transition] = []
        # Bootstrap value per env group, set by hold_open_tails().
        self._bootstrap: dict[int, float] = {}

    def add(self, transition: Transition) -> None:
        self.transitions.append(transition)

    def __len__(self) -> int:
        return len(self.transitions)

    def clear(self) -> None:
        """Drop everything, including transitions held over from the last rollout."""
        self.transitions.clear()
        self._held = []
        self._bootstrap = {}

    def begin_rollout(self) -> None:
        """Start a new rollout, keeping the transitions ``hold_open_tails`` held back.

        They come first, so each environment's sequence stays chronological.
        """
        self.transitions = list(self._held)
        self._held = []
        self._bootstrap = {}

    def hold_open_tails(self) -> None:
        """Hold back each environment's last transition when its game is still running.

        A rollout usually stops in the middle of a game. The return of the
        last decision made there is not known yet, and treating what follows
        as worth zero biases every advantage before it. Instead that decision
        is kept for the next rollout (``begin_rollout``), where it is followed
        by the rest of its game, and the decisions before it bootstrap from
        its value estimate (``compute_gae``). Needs ``env_idx``; a buffer
        without it is left alone. Calling it again before the next
        ``begin_rollout`` does nothing.
        """
        if self._held:
            return
        if not self.transitions or any(tr.env_idx is None for tr in self.transitions):
            return
        last: dict[int, int] = {}
        for t, tr in enumerate(self.transitions):
            last[int(tr.env_idx)] = t
        drop = {t for t in last.values() if not self.transitions[t].done}
        if not drop:
            return
        for t in sorted(drop):
            tr = self.transitions[t]
            self._held.append(tr)
            self._bootstrap[int(tr.env_idx)] = float(tr.value)
        self.transitions = [tr for t, tr in enumerate(self.transitions) if t not in drop]

    def compute_gae(
        self, last_val: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Generalized Advantage Estimator (GAE) and returns.

        When transitions carry ``env_idx``, GAE is computed independently within
        each environment's sub-sequence and written back in buffer order, and a
        sequence cut off by the end of the rollout bootstraps from the value of
        the transition ``hold_open_tails`` held back. This
        matters whenever one buffer holds transitions from several concurrent
        games: bootstrapping a value from an unrelated game's next step mixes
        trajectories and biases the advantage estimate.
        """
        n = len(self.transitions)
        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)
        if n == 0:
            return advantages, returns

        groups = self._index_groups()
        for idx_seq in groups:
            last_gae = 0.0
            # The value of the decision held back after this group's last
            # transition, when there is one (see hold_open_tails).
            env_key = self.transitions[idx_seq[0]].env_idx
            tail_val = (
                self._bootstrap.get(int(env_key), last_val) if env_key is not None else last_val
            )
            for pos in reversed(range(len(idx_seq))):
                t = idx_seq[pos]
                tr = self.transitions[t]
                next_val = (
                    tail_val
                    if pos == len(idx_seq) - 1
                    else self.transitions[idx_seq[pos + 1]].value
                )
                next_non_terminal = 0.0 if tr.done else 1.0

                delta = tr.reward + self.gamma * next_val * next_non_terminal - tr.value
                last_gae = (
                    delta
                    + self.gamma * self.gae_lambda * next_non_terminal * last_gae
                )
                advantages[t] = last_gae
                returns[t] = advantages[t] + tr.value

        return advantages, returns

    def _index_groups(self) -> list[list[int]]:
        """Group buffer positions into per-environment chronological sequences.

        Returns a single group spanning the whole buffer when ``env_idx`` is not
        populated, which preserves the original flat behaviour.
        """
        if any(tr.env_idx is None for tr in self.transitions):
            return [list(range(len(self.transitions)))]

        by_env: dict[int, list[int]] = {}
        for t, tr in enumerate(self.transitions):
            by_env.setdefault(int(tr.env_idx), []).append(t)
        return [by_env[k] for k in sorted(by_env)]
