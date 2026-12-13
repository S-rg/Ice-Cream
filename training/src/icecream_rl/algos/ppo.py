"""Masked Recurrent Proximal Policy Optimization (PPO) with auxiliary belief loss and hparam tuning."""

from __future__ import annotations

import copy
import os
from typing import Any, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from icecream import (
    ACTION_LAYOUT_VERSION,
    INFOSET_SCHEMA_VERSION,
    RuleConfig,
    __version__ as icecream_ver,
)
from icecream_rl.algos.base import CheckpointManifest, Trainer, check_flat_obs_version
from icecream_rl.algos.league_onpolicy import OnPolicyLeagueMixin
from icecream_rl.algos.recurrent import sequence_forward, _rows, approx_kl, trajectory_minibatches
from icecream_rl.algos.registry import register_trainer
from icecream_rl.models.base import PolicyNet, PolicyOutput
from icecream_rl.obs.privileged import PRIV_DIM, encode_privileged_state, extract_belief_targets
from icecream_rl.obs.registry import get_obs_view
from icecream_rl.obs.tokens import TokensBatch
from icecream_rl.rollout.collector import TrajectoryBuffer, Transition
from icecream_rl.rollout.opponent_sampler import OpponentSampler
from icecream_rl.rollout.rewards import (
    compute_final_reward,
    compute_shaped_reward,
    compute_terminal_shaping,
)
from icecream_rl.rollout.vec_env import VecEnv


@register_trainer("ppo")
class PPOTrainer(OnPolicyLeagueMixin, Trainer):
    """Masked PPO Trainer with support for recurrent states, belief loss, and hyperparameter tuning."""

    def __init__(
        self,
        model: PolicyNet,
        rules: RuleConfig | None = None,
        num_envs: int = 16,
        rollout_steps: int = 64,
        lr: float = 3e-4,
        lr_schedule: str = "constant",  # 'constant', 'linear_decay', 'cosine'
        optimizer_type: str = "adam",  # 'adam', 'adamw', 'rmsprop'
        weight_decay: float = 0.0,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        clip_val_loss: bool = True,
        c_v: float = 0.5,
        c_b: float = 0.5,
        c_e: float = 0.01,
        c_e_end: Optional[float] = None,
        epochs: int = 4,
        num_minibatches: int = 4,
        target_kl: Optional[float] = 0.02,
        max_grad_norm: float = 0.5,
        max_total_steps: int = 100_000,
        device: str = "cpu",
        opponent_sampler: Optional[OpponentSampler] = None,
        model_cfg: Optional[dict[str, Any]] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.model = model
        # Recorded in checkpoints so the model can be rebuilt for evaluation.
        self.model_cfg = dict(model_cfg) if model_cfg else None
        self.rules = rules if rules is not None else RuleConfig()
        self.num_envs = num_envs
        self.rollout_steps = rollout_steps
        self.base_lr = lr
        self.lr_schedule = lr_schedule
        self.weight_decay = weight_decay
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.clip_val_loss = clip_val_loss
        self.c_v = c_v
        self.c_b = c_b
        self.c_e_start = c_e
        self.c_e_end = c_e_end if c_e_end is not None else c_e
        self.epochs = epochs
        self.num_minibatches = num_minibatches
        self.target_kl = target_kl
        self.max_grad_norm = max_grad_norm
        self.max_total_steps = max_total_steps
        self.device = torch.device(device)
        self.model.to(self.device)

        # Initialize chosen optimizer
        opt_cls = {
            "adam": optim.Adam,
            "adamw": optim.AdamW,
            "rmsprop": optim.RMSprop,
        }.get(optimizer_type.lower(), optim.Adam)
        self.optimizer = opt_cls(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )

        self.env = VecEnv(
            num_envs=num_envs,
            rules=self.rules,
            auto_reset=True,
            seed=None if seed is None else seed + 1,
        )
        self.env.reset()

        # Seats not played by the learner. By default the learner's own network
        # plays every seat (self-play) and learns from all of them; set_league()
        # or an explicit opponent_sampler hands the other seats of a game to
        # other agents, and the learner's seat is drawn at random per game so
        # it trains as first and later movers alike.
        self._explicit_sampler = opponent_sampler is not None
        self.opp_sampler = (
            opponent_sampler if opponent_sampler is not None else OpponentSampler()
        )
        self.league: Any = None
        self.num_players = self.rules.num_players
        self._rng = np.random.default_rng(seed)
        self.obs_view_fn = get_obs_view(self.model.obs_view)
        self.buffer = TrajectoryBuffer(gamma=gamma, gae_lambda=gae_lambda)
        self.total_steps = 0

        self._controllers: list[list[Any]] = [
            [None] * self.num_players for _ in range(num_envs)
        ]
        self._rec: list[Optional[torch.Tensor]] = [
            self.model.initial_state(num_envs, device=self.device)
            for _ in range(self.num_players)
        ]
        # Latest transition per (game, seat) trajectory, keyed by
        # ``env_idx = game * num_players + seat``, with the infoset it was
        # decided from. Its shaping reward is filled in at that seat's next
        # decision (or at the game's end), so it spans opponents' turns too.
        self._pending: dict[int, tuple[Transition, Any]] = {}
        for i in range(num_envs):
            self._start_episode(i)

    def _adjust_lr_and_entropy(self) -> float:
        """Update learning rate and entropy coefficient according to schedule."""
        progress = min(1.0, float(self.total_steps) / max(1, self.max_total_steps))

        if self.lr_schedule == "linear_decay":
            current_lr = self.base_lr * (1.0 - progress)
        elif self.lr_schedule == "cosine":
            # float(): a NumPy scalar in the optimizer state makes the checkpoint
            # unreadable by torch.load, which only unpickles plain types.
            current_lr = float(self.base_lr * 0.5 * (1.0 + np.cos(np.pi * progress)))
        else:
            current_lr = self.base_lr

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = current_lr

        current_ce = self.c_e_start + progress * (self.c_e_end - self.c_e_start)
        return float(current_ce)

    # ------------------------------------------------------------ opponents

    def set_league(self, league: Any) -> None:
        """Draw opponents for the non-learner seats from a snapshot league, per game."""
        self.league = league

    def _sample_opponent(self) -> Any:
        if self.league is not None:
            return self.league.sample_opponent()
        if self._explicit_sampler:
            return self.opp_sampler.sample_opponent()
        return None  # self-play: the learner's own network plays the seat

    def _start_episode(self, i: int) -> None:
        """Choose who plays each seat of game ``i`` and reset its memory.

        The learner takes one seat chosen uniformly at random; every other
        seat goes to a sampled opponent, or to the learner itself in self-play
        (``None``). Every seat whose controller is ``None`` is learned from.
        """
        ctrl: list[Any] = [None] * self.num_players
        learner_seat = int(self._rng.integers(0, self.num_players))
        for seat in range(self.num_players):
            if seat == learner_seat:
                continue
            opp = self._sample_opponent()
            if opp is not None:
                a = copy.copy(opp)
                a.reset(seat, self.rules, int(self._rng.integers(0, 2**31 - 1)))
                ctrl[seat] = a
        self._controllers[i] = ctrl
        for h in self._rec:
            if h is not None:
                h[i].zero_()
        for seat in range(self.num_players):
            self._pending.pop(self._traj_key(i, seat), None)

    def _traj_key(self, env: int, seat: int) -> int:
        return env * self.num_players + seat

    def collect_rollouts(self) -> None:
        """Collect ``rollout_steps`` steps of every game; learn from every learner seat.

        Each seat played by the learner's own network is its own trajectory
        (``env_idx = game * num_players + seat``) with its own recurrent state,
        so first- and later-mover positions are both trained on. Seats given
        to league opponents are played by those agents. When a game ends, every
        learner seat's last transition in it receives that seat's final reward,
        and GAE does not bootstrap across games or seats.

        Shaping is potential-based between a seat's consecutive decisions:
        a transition gets ``gamma * Phi(s_next) - Phi(s)`` when the same seat
        next decides at ``s_next``, so changes during opponents' turns count,
        and its last decision of a game gets ``-Phi(s)`` (``Phi = 0`` at the
        end). The terms telescope, leaving the optimal policy unchanged.

        A game still running when the rollout stops keeps each learner seat's last
        decision for the next rollout (``TrajectoryBuffer.hold_open_tails``),
        so that decision is learned from once its outcome is known, including
        when another seat ends the game after the rollout boundary.
        """
        # Pending decisions held over from the last rollout stay in _pending:
        # they are the same objects begin_rollout puts back in the buffer.
        self.buffer.begin_rollout()
        self.model.eval()
        n = self.num_envs

        for _ in range(self.rollout_steps):
            seats = self.env.current_players()
            masks = self.env.legal_masks()
            infos = self.env.infosets()
            obs_data = self.obs_view_fn(infos)
            masks_t = torch.from_numpy(masks).bool().to(self.device)
            if self.model.obs_view == "flat" and not isinstance(obs_data, torch.Tensor):
                obs_t = torch.from_numpy(obs_data).float().to(self.device)
            elif self.model.obs_view == "tokens":
                obs_t = obs_data.to(self.device)
            else:
                obs_t = obs_data

            actions = np.zeros(n, dtype=np.int32)
            logprobs = np.zeros(n, dtype=np.float32)
            values = np.zeros(n, dtype=np.float32)
            h_before: list[Optional[np.ndarray]] = [None] * n

            # Privileged features describe the state the learner decides in.
            # The critic reads them during the rollout too, so the values
            # that GAE uses come from the same function the update trains.
            pre: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for i in range(n):
                if self._controllers[i][seats[i]] is None:
                    g = self.env.batch_game.games[i]
                    pre[i] = (
                        encode_privileged_state(g, seat=int(seats[i])),
                        extract_belief_targets(g, seat=int(seats[i])),
                    )

            model_idx = [i for i in range(n) if self._controllers[i][seats[i]] is None]
            if model_idx:
                priv_np = np.zeros((len(model_idx), PRIV_DIM), dtype=np.float32)
                for k, i in enumerate(model_idx):
                    priv_np[k] = pre[i][0]
                priv_t = torch.from_numpy(priv_np).to(self.device)
                idx_t = torch.tensor(model_idx, dtype=torch.long, device=self.device)
                sub_obs = (
                    obs_t.index_select(idx_t) if isinstance(obs_t, TokensBatch) else obs_t[idx_t]
                )
                has_rec = self._rec[0] is not None
                h = (
                    torch.stack([self._rec[seats[i]][i] for i in model_idx], dim=0)
                    if has_rec else None
                )
                with torch.no_grad():
                    out: PolicyOutput = self.model(sub_obs, h, masks_t[idx_t], privileged=priv_t)
                for k, i in enumerate(model_idx):
                    if has_rec and out.state is not None:
                        h_before[i] = h[k].cpu().numpy()
                        self._rec[seats[i]][i] = out.state[k]
                    legal = np.flatnonzero(masks[i])
                    dist = torch.distributions.Categorical(logits=out.logits[k, legal])
                    choice = dist.sample()
                    actions[i] = legal[choice.item()]
                    logprobs[i] = dist.log_prob(choice).item()
                    if out.value is not None:
                        values[i] = float(out.value[k].item())
            for i in range(n):
                ctrl = self._controllers[i][seats[i]]
                if ctrl is not None:
                    actions[i] = int(ctrl.act_player(infos[i], masks[i]))

            step_res = self.env.step(actions)
            self.total_steps += n

            for i in range(n):
                for ctrl in self._controllers[i]:
                    if ctrl is not None:
                        for ev in step_res.events[i]:
                            ctrl.observe(ev)
                done = bool(step_res.dones[i])
                seat = int(seats[i])
                if i in pre:
                    key = self._traj_key(i, seat)
                    # This decision is the seat's next one after its pending one.
                    prev = self._pending.pop(key, None)
                    if prev is not None:
                        prev[0].reward += compute_shaped_reward(
                            prev[1], infos[i], gamma=self.gamma
                        )
                    reward = 0.0
                    if done:
                        reward = compute_final_reward(
                            step_res.returns[i], seat=seat
                        ) + compute_terminal_shaping(infos[i])
                    priv_vec, b_targets = pre[i]
                    single_obs = (
                        obs_data[i]
                        if not isinstance(obs_data, TokensBatch)
                        else self.obs_view_fn(infos[i])
                    )
                    self.buffer.add(
                        Transition(
                            obs=single_obs,
                            mask=masks[i],
                            action=actions[i],
                            logprob=logprobs[i],
                            value=values[i],
                            reward=reward,
                            done=done,
                            state=h_before[i],
                            belief_target=b_targets,
                            privileged=priv_vec,
                            env_idx=key,
                        )
                    )
                    if not done:
                        self._pending[key] = (self.buffer.transitions[-1], infos[i])
                if done:
                    # Credit every other learner seat with its own result.
                    for other in range(self.num_players):
                        if other == seat and i in pre:
                            continue
                        prev = self._pending.pop(self._traj_key(i, other), None)
                        if prev is not None:
                            tr, info = prev
                            tr.reward += compute_final_reward(
                                step_res.returns[i], seat=other
                            ) + compute_terminal_shaping(info)
                            tr.done = True
                if done:
                    self._start_episode(i)

    def train_step(self) -> dict[str, float]:
        self.collect_rollouts()
        if len(self.buffer) == 0:
            return {"loss": 0.0}

        current_ce = self._adjust_lr_and_entropy()
        return self._update_from_buffer(current_ce)

    def _update_from_buffer(self, current_ce: float) -> dict[str, float]:
        """``epochs`` passes of the PPO (or A2C) objective over ``self.buffer``."""
        # Games still in progress: keep each one's last decision for the next
        # rollout and bootstrap the earlier ones from its value.
        self.buffer.hold_open_tails()
        if len(self.buffer) == 0:
            return {"loss": 0.0, "steps": float(self.total_steps)}
        advantages, returns = self.buffer.compute_gae()
        adv_tensor = torch.from_numpy(advantages).float().to(self.device)
        ret_tensor = torch.from_numpy(returns).float().to(self.device)

        if len(adv_tensor) > 1:
            adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)

        self.model.train()
        batch_actions = torch.tensor(
            [tr.action for tr in self.buffer.transitions], dtype=torch.int64
        ).to(self.device)
        batch_old_logprobs = torch.tensor(
            [tr.logprob for tr in self.buffer.transitions], dtype=torch.float32
        ).to(self.device)
        batch_old_values = torch.tensor(
            [tr.value for tr in self.buffer.transitions], dtype=torch.float32
        ).to(self.device)
        batch_masks = torch.from_numpy(
            np.stack([tr.mask for tr in self.buffer.transitions], axis=0)
        ).bool().to(self.device)

        obs_list = [tr.obs for tr in self.buffer.transitions]
        if self.model.obs_view == "flat":
            batch_obs = torch.from_numpy(np.stack(obs_list, axis=0)).float().to(self.device)
        elif self.model.obs_view == "tokens":
            batch_obs = TokensBatch(
                slot_rank=torch.cat([o.slot_rank for o in obs_list], dim=0).to(self.device),
                owner_idx=torch.cat([o.owner_idx for o in obs_list], dim=0).to(self.device),
                slot_idx=torch.cat([o.slot_idx for o in obs_list], dim=0).to(self.device),
                slot_flags=torch.cat([o.slot_flags for o in obs_list], dim=0).to(self.device),
                phase=torch.cat([o.phase for o in obs_list], dim=0).to(self.device),
                drawn=torch.cat([o.drawn for o in obs_list], dim=0).to(self.device),
                discard_top=torch.cat([o.discard_top for o in obs_list], dim=0).to(self.device),
                glob=torch.cat([o.glob for o in obs_list], dim=0).to(self.device),
                pad_mask=torch.cat([o.pad_mask for o in obs_list], dim=0).to(self.device),
            )
        else:
            batch_obs = obs_list

        batch_priv = torch.from_numpy(
            np.stack([tr.privileged for tr in self.buffer.transitions], axis=0)
        ).float().to(self.device)

        batch_belief_targets = torch.from_numpy(
            np.stack([tr.belief_target for tr in self.buffer.transitions], axis=0)
        ).long().to(self.device)

        transitions = self.buffer.transitions
        keys = [tr.env_idx for tr in transitions]
        total_loss = 0.0
        total_pi_loss = 0.0
        total_val_loss = 0.0
        total_kl = 0.0
        n_updates = 0
        stop = False

        for _ in range(self.epochs):
            for mb in trajectory_minibatches(keys, self.num_minibatches, self._rng):
                idx = torch.as_tensor(mb, dtype=torch.long, device=self.device)
                mb_tr = [transitions[i] for i in mb.tolist()]
                # Recurrent memory is carried along each game as in the rollout.
                out: PolicyOutput = sequence_forward(
                    self.model, _rows(batch_obs, idx), batch_masks[idx],
                    batch_priv[idx], mb_tr,
                )
                mb_actions = batch_actions[idx]
                mb_old_lp = batch_old_logprobs[idx]
                mb_old_v = batch_old_values[idx]
                mb_adv = adv_tensor[idx]
                mb_ret = ret_tensor[idx]
                mb_belief = batch_belief_targets[idx]

                dist = torch.distributions.Categorical(logits=out.logits)
                new_logprobs = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                # Policy loss
                pi_loss = self._policy_loss(new_logprobs, mb_old_lp, mb_adv)

                # Value loss (with optional clipping)
                if self.clip_val_loss:
                    v_clipped = mb_old_v + torch.clamp(
                        out.value - mb_old_v, -self.clip_eps, self.clip_eps
                    )
                    vf_loss1 = (out.value - mb_ret) ** 2
                    vf_loss2 = (v_clipped - mb_ret) ** 2
                    val_loss = 0.5 * torch.max(vf_loss1, vf_loss2).mean()
                else:
                    val_loss = 0.5 * nn.MSELoss()(out.value, mb_ret)

                # Auxiliary belief loss
                aux_losses = self.model.aux_losses(out, {"belief": mb_belief})
                belief_loss = aux_losses.get("belief", torch.tensor(0.0, device=self.device))

                loss = pi_loss + self.c_v * val_loss + self.c_b * belief_loss - current_ce * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_loss += loss.item()
                total_pi_loss += pi_loss.item()
                total_val_loss += val_loss.item()
                with torch.no_grad():
                    kl = approx_kl(new_logprobs, mb_old_lp).item()
                total_kl += kl
                n_updates += 1
                if self.target_kl is not None and kl > 1.5 * self.target_kl:
                    stop = True
                    break
            if stop:
                break


        return {
            "loss": total_loss / max(n_updates, 1),
            "policy_loss": total_pi_loss / max(n_updates, 1),
            "value_loss": total_val_loss / max(n_updates, 1),
            "approx_kl": total_kl / max(n_updates, 1),
            "grad_steps": float(n_updates),
            "early_stopped": float(stop),
            "lr": self.optimizer.param_groups[0]["lr"],
            "entropy_coeff": current_ce,
            "steps": float(self.total_steps),
        }

    # League hooks (OnPolicyLeagueMixin): one buffer for every seat this
    # learner holds; GAE runs per (game, seat) trajectory.

    def _league_model(self) -> PolicyNet:
        return self.model

    def _league_clear(self) -> None:
        self.buffer.begin_rollout()

    def _league_reset(self) -> None:
        self.buffer.clear()
        self._pending.clear()

    def _league_add(self, seat: int, env: int, tr: Transition) -> None:
        tr.env_idx = env * self.num_players + seat
        self.buffer.add(tr)

    def _league_size(self) -> int:
        return len(self.buffer)

    def _league_update(self, current_ce: float) -> dict[str, float]:
        return self._update_from_buffer(current_ce)

    def _policy_loss(
        self, new_logprobs: torch.Tensor, old_logprobs: torch.Tensor, adv: torch.Tensor
    ) -> torch.Tensor:
        """PPO clipped surrogate objective (A2C overrides this)."""
        ratios = torch.exp(new_logprobs - old_logprobs)
        surr1 = ratios * adv
        surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
        return -torch.min(surr1, surr2).mean()

    algo_name = "ppo"

    def save_checkpoint(self, path: str) -> CheckpointManifest:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        manifest = CheckpointManifest(
            model_name=self.model.__class__.__name__,
            config=self.model_cfg
            or {"d_rnn": getattr(self.model, "d_rnn", getattr(self.model, "hidden_dim", 256))},
            obs_view=self.model.obs_view,
            icecream_version=icecream_ver,
            action_layout_version=ACTION_LAYOUT_VERSION,
            infoset_schema_version=INFOSET_SCHEMA_VERSION,
            rules_hash=self.rules.rule_hash(),
            total_steps=self.total_steps,
            algo_name=self.algo_name,
        )
        torch.save(
            {
                "manifest": manifest.to_dict(),
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )
        return manifest

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        manifest = ckpt["manifest"]
        check_flat_obs_version(manifest)
        if manifest["action_layout_version"] != ACTION_LAYOUT_VERSION:
            raise ValueError("Mismatched ACTION_LAYOUT_VERSION in checkpoint")
        if manifest["infoset_schema_version"] != INFOSET_SCHEMA_VERSION:
            raise ValueError("Mismatched INFOSET_SCHEMA_VERSION in checkpoint")
        ckpt_rules_hash = manifest.get("rules_hash")
        if ckpt_rules_hash is not None and ckpt_rules_hash != self.rules.rule_hash():
            raise ValueError(
                f"Checkpoint rules_hash {ckpt_rules_hash} does not match the "
                f"current ruleset {self.rules.rule_hash()}; these weights cannot "
                "be resumed under different rules."
            )

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.total_steps = manifest.get("total_steps", 0)
