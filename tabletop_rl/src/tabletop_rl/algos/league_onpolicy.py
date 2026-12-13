"""The population-league learner interface for on-policy trainers (PPO, A2C, MAPPO).

Those trainers collect self-play data with their own loops. In a league the
league runs the games instead, and calls the learner interface that
:class:`~icecream_rl.algos.seat_base.SeatTrainerBase` defines:

* ``policy_fn`` samples actions for every game waiting on a seat this learner
  holds, in one batched forward pass. It keeps one recurrent state per
  (game, seat), so the learner can sit in several seats of several games at
  once, and returns, per decision, what the update needs later: the
  observation in the model's own view, the log-probability and value, and the
  privileged state and belief targets of the position it decided in.
* ``emit`` turns each finished decision into a PPO :class:`Transition`. The
  reward is the shaping term between this seat's consecutive decisions, or the
  final result on the seat's last decision of a game (every seat that played
  gets it, whoever made the last move).
* ``end_collect`` runs the trainer's own update (``_league_update``) on what
  was collected, with its usual learning-rate and entropy schedules.

The trainer supplies six small hooks: ``_league_model``, ``_league_clear``
(start a collection period), ``_league_reset`` (drop everything, on binding to
new games), ``_league_add``, ``_league_size`` and ``_league_update``.

Differences from self-play training, all inherent to sharing the games:
transitions are on the learner's every seat, not only seat 0 (PPO) or each
seat's own buffer (MAPPO); shaping is measured between the seat's own
decisions, exactly as in self-play; and a decision still pending when a
round ends is learned from in the next round, when its outcome is known.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import torch

from icecream_rl.obs.privileged import encode_privileged_state, extract_belief_targets
from icecream_rl.obs.tokens import TokensBatch
from icecream_rl.rollout.collector import Transition
from icecream_rl.rollout.rewards import compute_shaped_reward, compute_terminal_shaping


class OnPolicyLeagueMixin:
    """Learner interface for trainers with a PPO-style buffer and update."""

    league_needs_games = True  # policy_fn reads the live games (game_of)
    # The trained policy is stochastic (sampled during rollouts); snapshots and
    # evaluation sample from it too rather than playing an exploitable argmax.
    eval_temperature = 1.0

    # ----------------------------------------------------------- binding

    def bind_envs(self, num_envs: int, game_of: Optional[Callable[[int], Any]] = None) -> None:
        """``game_of(i)`` returns the live Game of the league's game ``i``,
        which the privileged critic input and belief targets are computed from."""
        if game_of is None:
            raise ValueError(f"{type(self).__name__} needs the league's games (game_of)")
        self._lg_game_of = game_of
        self._lg_h: dict[tuple[int, int], torch.Tensor] = {}
        # Decisions held over from other games (self-play, a previous league)
        # do not continue in these.
        self._league_reset()

    def on_episode_start(self, env: int, learner_seats: list[int]) -> None:
        # A new game in ``env``: forget the memory of every seat of the old one,
        # including seats this learner does not hold in the new game.
        for seat in range(self.num_players):
            self._lg_h.pop((env, seat), None)

    # ------------------------------------------------------- collection

    def begin_collect(self) -> None:
        self._league_clear()

    def policy_fn(self, seat: int, idxs: list[int], obs: Any, masks: np.ndarray, infos: list):
        model = self._league_model()
        model.eval()
        if model.obs_view == "flat" and isinstance(obs, np.ndarray):
            batch = obs  # the league already encoded the flat view
        else:
            batch = self.obs_view_fn(list(infos))
        if isinstance(batch, TokensBatch):
            obs_t = batch.to(self.device)
        else:
            obs_t = torch.as_tensor(np.asarray(batch), dtype=torch.float32, device=self.device)
        masks_t = torch.as_tensor(masks, dtype=torch.bool, device=self.device)

        h0 = model.initial_state(1, device=self.device)
        h = None
        if h0 is not None:
            h = torch.stack([self._lg_h.get((i, seat), h0[0]) for i in idxs], dim=0)

        # The privileged state of each position, read by the critic here as in
        # the update, so the values GAE uses come from the trained function.
        privs = [encode_privileged_state(self._lg_game_of(i), seat=seat) for i in idxs]
        priv_t = torch.as_tensor(np.stack(privs), dtype=torch.float32, device=self.device)

        with torch.no_grad():
            out = model(obs_t, h, masks_t, privileged=priv_t)

        actions = np.zeros(len(idxs), dtype=np.int64)
        metas = []
        for k, i in enumerate(idxs):
            legal = np.flatnonzero(masks[k])
            dist = torch.distributions.Categorical(logits=out.logits[k, legal])
            choice = dist.sample()
            actions[k] = legal[choice.item()]
            if h is not None and out.state is not None:
                self._lg_h[(i, seat)] = out.state[k]
            game = self._lg_game_of(i)
            metas.append({
                "obs": batch[k] if not isinstance(batch, TokensBatch) else self.obs_view_fn(infos[k]),
                "logprob": float(dist.log_prob(choice).item()),
                "value": float(out.value[k].item()) if out.value is not None else 0.0,
                "state": h[k].cpu().numpy() if h is not None else None,
                "privileged": privs[k],
                "belief": extract_belief_targets(game, seat=seat),
            })
        return actions, metas

    def emit(self, t: Any) -> None:
        m = t.meta
        if t.done:
            reward = float(t.reward) + compute_terminal_shaping(t.info)
        else:
            reward = compute_shaped_reward(t.info, t.next_info, gamma=self.gamma)
        self._league_add(t.seat, t.env, Transition(
            obs=m["obs"], mask=t.mask, action=int(t.action), logprob=m["logprob"],
            value=m["value"], reward=reward, done=bool(t.done), state=m["state"],
            belief_target=m["belief"], privileged=m["privileged"],
        ))

    def end_collect(self) -> dict[str, float]:
        if self._league_size() == 0:
            return {"loss": 0.0, "steps": float(self.total_steps)}
        current_ce = self._adjust_lr_and_entropy()
        return self._league_update(current_ce)
