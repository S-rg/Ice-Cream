"""Runs many games at once and turns every learner decision into a transition.

In a turn-based game a player acts, then waits while others act. For a learner
in that seat, the *next state* of a decision is that player's next decision (or
the end of the game), not the next step of the shared game.
:class:`MultiSeatCollector` does that bookkeeping across ``num_envs`` games and
hands each finished decision to its learner as a :class:`SeatTransition`.

Who plays each seat is decided when a game starts, by a lineup function
(usually an :class:`~tabletop_rl.opponents.OpponentProvider`). A seat's
controller is a learner index (an int; learner 0 in single-learner training) or
a frozen :class:`~tabletop_rl.agents.Agent`, whose seats produce no transitions.
One collector can drive several learners at once (the population league).

When the game implements ``potential(player)``, each transition carries the
potential at the decision (``phi``) and at the player's next decision
(``next_phi``, 0 at the end) for potential-based shaping.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from tabletop_rl.agents.base import Agent, DecisionContext
from tabletop_rl.core.game import Game, capabilities_of
from tabletop_rl.core.vec import VecGame


@dataclass
class SeatTransition:
    env: int
    seat: int
    obs: Any
    mask: np.ndarray
    action: int
    reward: float
    done: bool
    next_obs: Any = None
    next_mask: Optional[np.ndarray] = None
    phi: float = 0.0
    next_phi: float = 0.0
    meta: Any = None
    returns: Optional[np.ndarray] = None  # every player's final return, on the done transition


class PolicyContext:
    """What a learner's ``policy_fn`` may read about the games it acts in."""

    def __init__(self, collector: "MultiSeatCollector") -> None:
        self._c = collector

    def game(self, env: int) -> Game:
        return self._c.vec.games[env]

    @property
    def spec(self):
        return self._c.vec.spec


# policy_fn(seat, env_indices, obs_list, masks, ctx) -> (actions, metas or None)
# A policy_fn with ``all_seats = True`` is called once for all of its seats, with
# ``seat`` an int array (one seat per env index): one batch instead of one per seat.
PolicyFn = Callable[[int, list[int], list[Any], np.ndarray, PolicyContext], tuple[np.ndarray, Optional[Sequence[Any]]]]
LineupFn = Callable[[int, np.random.Generator], list[Any]]


def learner_index(ctrl: Any) -> Optional[int]:
    if isinstance(ctrl, (int, np.integer)) and not isinstance(ctrl, bool):
        return int(ctrl)
    return None


def self_play_lineup(num_players: int) -> LineupFn:
    return lambda env, rng: [0] * num_players


class MultiSeatCollector:
    def __init__(
        self,
        make_game: Callable[[], Game],
        num_envs: int,
        lineup_fn: Optional[LineupFn] = None,
        seed: Optional[int] = None,
        on_episode_start: Optional[Callable[[int, list[Any]], None]] = None,
        on_episode_end: Optional[Callable[[int, list[Any], np.ndarray, int], None]] = None,
        record_actions: bool = False,
        use_potential: bool = True,
    ) -> None:
        self.vec = VecGame(make_game, num_envs=num_envs, seed=None if seed is None else seed + 1)
        self.spec = self.vec.spec
        self.num_envs = num_envs
        self.num_players = self.spec.num_players
        self.rng = np.random.default_rng(seed)
        self.lineup_fn = lineup_fn or self_play_lineup(self.num_players)
        self.on_episode_start = on_episode_start
        self.on_episode_end = on_episode_end
        self.record_actions = record_actions
        self.use_potential = use_potential and "potential" in capabilities_of(self.vec.games[0])
        self.ctx = PolicyContext(self)
        p = self.num_players
        self.pending: list[list[Optional[dict[str, Any]]]] = [[None] * p for _ in range(num_envs)]
        self.controllers: list[list[Any]] = [[0] * p for _ in range(num_envs)]
        self.action_log: list[list[tuple[int, int]]] = [[] for _ in range(num_envs)]
        self.total_steps = 0
        self.episodes = 0
        self.recent_returns: list[list[float]] = [[] for _ in range(p)]
        self.recent_actions: list[list[int]] = [[] for _ in range(p)]
        for i in range(num_envs):
            self._start_episode(i)

    def set_lineup(self, lineup_fn: LineupFn) -> None:
        self.lineup_fn = lineup_fn

    def restart_all(self) -> None:
        """Abandon every game in progress (e.g. after changing the lineup) and deal new ones."""
        for i in range(self.num_envs):
            self.vec.reset_one(i)
            self._start_episode(i)

    # ------------------------------------------------------------ episodes

    def _start_episode(self, i: int) -> None:
        ctrl = list(self.lineup_fn(i, self.rng))
        if len(ctrl) != self.num_players:
            raise ValueError(f"lineup returned {len(ctrl)} controllers for {self.num_players} seats")
        for seat, c in enumerate(ctrl):
            if learner_index(c) is None:
                a = c.copy() if hasattr(c, "copy") else copy.copy(c)
                a.reset(seat, self.spec, int(self.rng.integers(0, 2**31 - 1)))
                ctrl[seat] = a
        self.controllers[i] = ctrl
        self.pending[i] = [None] * self.num_players
        self.action_log[i] = []
        if self.on_episode_start is not None:
            self.on_episode_start(i, ctrl)

    def learner_seats(self, i: int, learner: int = 0) -> list[int]:
        return [s for s in range(self.num_players) if learner_index(self.controllers[i][s]) == learner]

    # ------------------------------------------------------------ collection

    def collect(self, steps: int, policy_fn: PolicyFn, emit: Callable[[SeatTransition], None]) -> None:
        self.recent_actions = [[] for _ in range(self.num_players)]
        for _ in range(steps):
            self.step_many([policy_fn], [emit])

    def step_many(self, policy_fns: Sequence[PolicyFn], emits: Sequence[Callable[[SeatTransition], None]]) -> None:
        """Advance every game one decision. Learner ``k`` acts through ``policy_fns[k]``."""
        n = self.num_envs
        games = self.vec.games
        seats = self.vec.current_players()
        masks = self.vec.legal_masks()
        actions = np.zeros(n, dtype=np.int64)
        groups: dict[tuple[int, int], list[int]] = {}
        obs_cache: dict[int, Any] = {}
        phis: dict[int, float] = {}

        for i in range(n):
            seat = int(seats[i])
            ctrl = self.controllers[i][seat]
            k = learner_index(ctrl)
            if k is None:
                g = games[i]
                ctx = DecisionContext(seat, self.spec, ctrl.rng if hasattr(ctrl, "rng") else self.rng,
                                      g if ctrl.caps.needs_game else None)
                actions[i] = int(ctrl.act(g.observation(seat), masks[i], ctx))
                continue
            obs_cache[i] = games[i].observation(seat)
            if self.use_potential:
                phis[i] = float(games[i].potential(seat))
            pend = self.pending[i][seat]
            if pend is not None:
                emits[k](SeatTransition(
                    env=i, seat=seat, obs=pend["obs"], mask=pend["mask"], action=pend["action"],
                    reward=0.0, done=False, next_obs=obs_cache[i], next_mask=masks[i],
                    phi=pend["phi"], next_phi=phis.get(i, 0.0), meta=pend["meta"],
                ))
                self.pending[i][seat] = None
            key = (k, -1) if getattr(policy_fns[k], "all_seats", False) else (k, seat)
            groups.setdefault(key, []).append(i)

        # Ask every learner before reading any answer, so learners in other processes overlap.
        answers = []
        for (k, seat), idxs in groups.items():
            seat_arg = seats[idxs].astype(np.int64) if seat < 0 else seat
            args = (seat_arg, idxs, [obs_cache[i] for i in idxs], masks[idxs], self.ctx)
            fn = policy_fns[k]
            submit = getattr(fn, "submit", None)
            answers.append((idxs, fn, submit(*args) if submit else fn(*args), submit is not None))
        for idxs, fn, answer, deferred in answers:
            acts, metas = fn.result(answer) if deferred else answer
            for j, i in enumerate(idxs):
                a = int(acts[j])
                actions[i] = a
                self.recent_actions[int(seats[i])].append(a)
                seat = int(seats[i])
                self.pending[i][seat] = {
                    "obs": obs_cache[i], "mask": masks[i], "action": a, "phi": phis.get(i, 0.0),
                    "meta": metas[j] if metas is not None else None,
                }

        if self.record_actions:
            for i in range(n):
                self.action_log[i].append((int(seats[i]), int(actions[i])))
        res = self.vec.step(actions)
        self.total_steps += n

        for i in np.flatnonzero(res.done):
            i = int(i)
            ret = res.returns[i]
            for seat in range(self.num_players):
                pend = self.pending[i][seat]
                if pend is None:
                    continue
                r = float(ret[seat])
                self.recent_returns[seat].append(r)
                if len(self.recent_returns[seat]) > 1000:
                    del self.recent_returns[seat][:-1000]
                emits[learner_index(self.controllers[i][seat])](SeatTransition(
                    env=i, seat=seat, obs=pend["obs"], mask=pend["mask"], action=pend["action"],
                    reward=r, done=True, phi=pend["phi"], next_phi=0.0, meta=pend["meta"],
                    returns=ret,
                ))
            self.episodes += 1
            if self.on_episode_end is not None:
                self.on_episode_end(i, list(self.controllers[i]), np.array(ret, copy=True), res.lengths[i])
            self._start_episode(i)

    def mean_recent_return(self, seat: int, last: int = 100) -> Optional[float]:
        r = self.recent_returns[seat][-last:]
        return float(np.mean(r)) if r else None
