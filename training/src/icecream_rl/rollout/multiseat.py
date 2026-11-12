"""Per-seat transition collection for value-based and tabular self-play trainers.

Ice Cream is a turn-based game where a seat acts, then waits while the other
seats act. For a learner in that seat, the next state of a decision is the
seat's *next* decision (or the end of the game), not the next step of the
shared environment. :class:`MultiSeatCollector` does that bookkeeping across
``num_envs`` concurrent games and hands each finished transition to the
trainer as a :class:`SeatTransition`.

Every seat is a learner by default. With a league attached, each seat of each
game may instead be played, for a whole game, by an opponent drawn from the
league (a frozen past snapshot or an anchor bot); those seats produce no
transitions. At least one seat of every game is always a learner.

The collector can also drive several learners at once (the population league):
a seat's controller is then a learner index ``k`` instead of ``None``, decisions
are batched per (learner, seat), and each learner's transitions go only to its
own ``emit``. A ``lineup_fn`` decides who plays each seat when a game starts.
``None`` is the same as learner 0, so single-learner training is the special
case of one learner and the default lineup.

This mirrors what RLCard's ``Env.run`` + ``reorganize`` produce (one
``(state, action, reward, next_state, done)`` per decision per player), computed
incrementally over a batch of games instead of one finished game at a time.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from icecream import InfoSet, RuleConfig
from icecream_rl.obs.registry import get_obs_view
from icecream_rl.rollout.rewards import compute_final_reward
from icecream_rl.rollout.vec_env import VecEnv


@dataclass
class SeatTransition:
    """One decision of one seat, completed once that seat acts again or the game ends."""

    env: int
    seat: int
    obs: Any
    mask: np.ndarray
    action: int
    reward: float
    done: bool
    next_obs: Any = None
    next_mask: Optional[np.ndarray] = None
    info: Optional[InfoSet] = None
    next_info: Optional[InfoSet] = None
    meta: Any = None


# policy_fn(seat, env_indices, obs[k], masks[k], infos[k]) -> (actions[k], metas[k] or None)
PolicyFn = Callable[
    [int, list[int], Any, np.ndarray, list[InfoSet]],
    tuple[np.ndarray, Optional[Sequence[Any]]],
]


def learner_index(ctrl: Any) -> Optional[int]:
    """The learner a seat controller stands for: ``None`` is learner 0, an int
    is that learner, anything else (a frozen Agent) is no learner."""
    if ctrl is None:
        return 0
    if isinstance(ctrl, (int, np.integer)) and not isinstance(ctrl, bool):
        return int(ctrl)
    return None


class MultiSeatCollector:
    """Runs ``num_envs`` games and turns every learner decision into a transition."""

    def __init__(
        self,
        rules: RuleConfig,
        num_envs: int,
        obs_view: Optional[str] = "flat",
        league: Any = None,
        seed: Optional[int] = None,
        on_episode_start: Optional[Callable[[int, list[int]], None]] = None,
        lineup_fn: Optional[Callable[[int], list[Any]]] = None,
        on_episode_end: Optional[Callable[[int, list[Any], np.ndarray], None]] = None,
        record_actions: bool = False,
        on_events: Optional[Callable[[int, list[Any]], None]] = None,
    ) -> None:
        self.rules = rules
        self.num_envs = num_envs
        self.num_players = rules.num_players
        self.env = VecEnv(
            num_envs=num_envs,
            rules=rules,
            auto_reset=True,
            seed=None if seed is None else seed + 1,
        )
        self.env.reset()
        self.obs_fn = get_obs_view(obs_view) if obs_view else None
        self.league = league
        self.rng = np.random.default_rng(seed)
        self.on_episode_start = on_episode_start
        # lineup_fn(env) -> one controller per seat: None or an int (a learner
        # index) for a learning seat, or an Agent for a frozen one.
        self.lineup_fn = lineup_fn
        # on_episode_end(env, controllers, scores) when a game finishes.
        self.on_episode_end = on_episode_end
        # on_events(env, events) after every step, for callers that keep their
        # own per-seat players outside self.controllers (e.g. imitation teachers).
        self.on_events = on_events
        # With record_actions, the seed and (seat, action) list of each game in
        # progress, enough to replay it (icecream.replay); read them in on_episode_end.
        self.record_actions = record_actions
        self.game_seeds: list[int] = [0] * num_envs
        self.action_log: list[list[tuple[int, int]]] = [[] for _ in range(num_envs)]

        p = self.num_players
        self.pending: list[list[Optional[dict[str, Any]]]] = [
            [None] * p for _ in range(num_envs)
        ]
        self.controllers: list[list[Any]] = [[None] * p for _ in range(num_envs)]
        self.total_steps = 0
        self.episodes = 0
        # Final rewards of learner seats in recently finished games, per seat.
        self.recent_rewards: list[list[float]] = [[] for _ in range(p)]
        # Actions learner seats took during the latest collect() call, per seat.
        self.recent_actions: list[list[int]] = [[] for _ in range(p)]
        for i in range(num_envs):
            self._start_episode(i)

    def set_league(self, league: Any) -> None:
        self.league = league

    # -------------------------------------------------------------- episodes

    def _start_episode(self, i: int) -> None:
        """Choose who plays each seat of game ``i`` for the game that just started."""
        p = self.num_players
        if self.lineup_fn is not None:
            ctrl = list(self.lineup_fn(i))
            if len(ctrl) != p:
                raise ValueError(f"lineup_fn returned {len(ctrl)} controllers for {p} seats")
            for seat, c in enumerate(ctrl):
                if learner_index(c) is None:
                    a = copy.copy(c)
                    a.reset(seat, self.rules, int(self.rng.integers(0, 2**31 - 1)))
                    ctrl[seat] = a
        else:
            ctrl = [None] * p
            if self.league is not None:
                for seat in range(p):
                    opp = self.league.sample_opponent()
                    if opp is not None:
                        a = copy.copy(opp)
                        a.reset(seat, self.rules, int(self.rng.integers(0, 2**31 - 1)))
                        ctrl[seat] = a
                if all(c is not None for c in ctrl):
                    # Keep at least one learner per game, or the game teaches nothing.
                    ctrl[int(self.rng.integers(0, p))] = None
        self.controllers[i] = ctrl
        self.pending[i] = [None] * p
        if self.record_actions:
            self.game_seeds[i] = int(self.env.batch_game.seeds[i])
            self.action_log[i] = []
        if self.on_episode_start is not None:
            self.on_episode_start(i, self.learner_seats(i))

    def learner_seats(self, i: int, learner: int = 0) -> list[int]:
        """Seats of game ``i`` played by ``learner`` (learner 0 by default)."""
        return [
            s for s in range(self.num_players)
            if learner_index(self.controllers[i][s]) == learner
        ]

    # ------------------------------------------------------------ collection

    def collect(
        self,
        steps: int,
        policy_fn: PolicyFn,
        emit: Callable[[SeatTransition], None],
    ) -> None:
        """Advance every game ``steps`` times, emitting completed transitions."""
        self.recent_actions = [[] for _ in range(self.num_players)]
        for _ in range(steps):
            self.step(policy_fn, emit)

    def step(self, policy_fn: PolicyFn, emit: Callable[[SeatTransition], None]) -> None:
        self.step_many([policy_fn], [emit])

    def step_many(
        self,
        policy_fns: Sequence[PolicyFn],
        emits: Sequence[Callable[[SeatTransition], None]],
    ) -> None:
        """Advance every game once; learner ``k`` acts through ``policy_fns[k]``
        and receives its own transitions through ``emits[k]``."""
        n = self.num_envs
        seats = self.env.current_players()
        masks = self.env.legal_masks()
        infos = self.env.infosets()
        obs = self.obs_fn(infos) if self.obs_fn is not None else [None] * n

        actions = np.zeros(n, dtype=np.int64)
        groups: dict[tuple[int, int], list[int]] = {}
        for i in range(n):
            seat = int(seats[i])
            ctrl = self.controllers[i][seat]
            k = learner_index(ctrl)
            pend = self.pending[i][seat]
            if pend is not None:
                # This seat's previous decision now has its next state.
                emits[k](
                    SeatTransition(
                        env=i, seat=seat, obs=pend["obs"], mask=pend["mask"],
                        action=pend["action"], reward=0.0, done=False,
                        next_obs=obs[i], next_mask=masks[i],
                        info=pend["info"], next_info=infos[i], meta=pend["meta"],
                    )
                )
                self.pending[i][seat] = None
            if k is not None:
                groups.setdefault((k, seat), []).append(i)
            else:
                actions[i] = int(ctrl.act_player(infos[i], masks[i]))

        # A policy with ``submit``/``result`` (a learner in another process) is
        # asked first and answered after every request is out, so learners in
        # different processes compute at the same time.
        answers = []
        for (k, seat), idxs in groups.items():
            sub_obs = (
                obs[idxs] if isinstance(obs, np.ndarray) else [obs[i] for i in idxs]
            )
            args = (seat, idxs, sub_obs, masks[idxs], [infos[i] for i in idxs])
            fn = policy_fns[k]
            submit = getattr(fn, "submit", None)
            answers.append((seat, idxs, fn, submit(*args) if submit else fn(*args), submit is not None))
        for seat, idxs, fn, answer, pending in answers:
            acts, metas = fn.result(answer) if pending else answer
            for j, i in enumerate(idxs):
                a = int(acts[j])
                actions[i] = a
                self.recent_actions[seat].append(a)
                self.pending[i][seat] = {
                    "obs": obs[i], "mask": masks[i], "action": a,
                    "info": infos[i], "meta": metas[j] if metas is not None else None,
                }

        if self.record_actions:
            for i in range(n):
                self.action_log[i].append((int(seats[i]), int(actions[i])))
        res = self.env.step(actions)
        self.total_steps += n

        for i in range(n):
            for seat, ctrl in enumerate(self.controllers[i]):
                if learner_index(ctrl) is None:
                    for ev in res.events[i]:
                        ctrl.observe(ev)
            if self.on_events is not None:
                self.on_events(i, res.events[i])
            if not res.dones[i]:
                continue
            scores = res.returns[i]
            for seat in range(self.num_players):
                pend = self.pending[i][seat]
                if pend is None:
                    continue
                r = compute_final_reward(scores, seat=seat)
                self.recent_rewards[seat].append(r)
                if len(self.recent_rewards[seat]) > 1000:
                    del self.recent_rewards[seat][:-1000]
                emits[learner_index(self.controllers[i][seat])](
                    SeatTransition(
                        env=i, seat=seat, obs=pend["obs"], mask=pend["mask"],
                        action=pend["action"], reward=r, done=True,
                        info=pend["info"], meta=pend["meta"],
                    )
                )
            self.episodes += 1
            if self.on_episode_end is not None:
                self.on_episode_end(i, list(self.controllers[i]), np.array(scores, copy=True))
            self._start_episode(i)

    def mean_recent_reward(self, seat: int, last: int = 100) -> Optional[float]:
        r = self.recent_rewards[seat][-last:]
        return float(np.mean(r)) if r else None
