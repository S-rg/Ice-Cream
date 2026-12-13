"""Multi-Agent Proximal Policy Optimization (MAPPO) with CTDE and Model Profiling.

Supports simultaneous learning across all player seats with strict per-seat
recurrent memory isolation and centralized critic (CTDE).
"""

from __future__ import annotations

import copy
import os
from typing import Any, Optional, Sequence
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
from icecream_rl.algos.recurrent import (
    _rows,
    approx_kl,
    sequence_forward,
    trajectory_minibatches,
)
from icecream_rl.algos.registry import register_trainer
from icecream_rl.models.base import PolicyNet, PolicyOutput
from icecream_rl.obs.privileged import PRIV_DIM, encode_privileged_state, extract_belief_targets
from icecream_rl.obs.registry import get_obs_view
from icecream_rl.obs.tokens import TokensBatch
from icecream_rl.rollout.collector import TrajectoryBuffer, Transition
from icecream_rl.rollout.rewards import (
    compute_final_reward,
    compute_shaped_reward,
    compute_terminal_shaping,
)
from icecream_rl.rollout.vec_env import VecEnv


def get_model_summary(model: nn.Module) -> dict[str, Any]:
    """Inspect and extract detailed architectural metrics from a model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary: dict[str, Any] = {
        "class_name": model.__class__.__name__,
        "obs_view": getattr(model, "obs_view", "flat"),
        "total_params": total_params,
        "trainable_params": trainable_params,
    }

    # Extract common structural attributes
    for attr in [
        "hidden_dim",
        "d_model",
        "d_rnn",
        "n_layers",
        "n_heads",
        "pooling",
        "priv_dim",
        "dropout",
    ]:
        if hasattr(model, attr):
            summary[attr] = getattr(model, attr)

    return summary


def log_model_profile(model: nn.Module, algo_name: str = "MAPPO", device: str = "cpu") -> None:
    """Print a clean, structured model profile banner for experiment visibility."""
    summary = get_model_summary(model)
    print("\n" + "=" * 60)
    print(f" {algo_name.upper()} MODEL ARCHITECTURE PROFILE ")
    print("=" * 60)
    print(f"  Class:             {summary['class_name']}")
    print(f"  Observation View:  {summary['obs_view']}")
    print(f"  Trainable Params:  {summary['trainable_params']:,} (Total: {summary['total_params']:,})")
    print(f"  Device:            {device}")

    hparams = {
        k: v
        for k, v in summary.items()
        if k not in ("class_name", "obs_view", "total_params", "trainable_params")
    }
    if hparams:
        formatted_hparams = ", ".join(f"{k}={v}" for k, v in hparams.items())
        print(f"  Key Architecture:  {formatted_hparams}")
    print("=" * 60 + "\n")


@register_trainer("mappo")
class MAPPOTrainer(OnPolicyLeagueMixin, Trainer):
    """Multi-Agent PPO Trainer.

    Features:
    - Simultaneous learning across all player seats.
    - Centralized Training with Decentralized Execution (CTDE) via oracle privileged state.
    - Strict per-seat recurrent state isolation (no cross-seat memory contamination).
    - Support for Parameter Sharing (default) or Heterogeneous policies.
    - Transparent model architecture profiling and hyperparameter tracking.
    """

    def __init__(
        self,
        model: PolicyNet | dict[str, PolicyNet] | Sequence[PolicyNet],
        rules: RuleConfig | None = None,
        shared_policy: bool = True,
        num_envs: int = 16,
        rollout_steps: int = 32,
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
        model_cfg: Optional[dict[str, Any]] = None,
        seat_model_cfgs: Optional[Sequence[dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> None:
        self.rules = rules if rules is not None else RuleConfig()
        self.num_players = self.rules.num_players
        self.num_envs = num_envs
        self.rollout_steps = rollout_steps
        self.shared_policy = shared_policy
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
        self.model_cfg = model_cfg or {}
        # Per-seat model configs, recorded in checkpoints so each seat's policy
        # can be rebuilt on its own (seats may differ in architecture).
        self.seat_model_cfgs = list(seat_model_cfgs) if seat_model_cfgs else None
        self.total_steps = 0

        # Setup models and optimizers
        opt_cls = {
            "adam": optim.Adam,
            "adamw": optim.AdamW,
            "rmsprop": optim.RMSprop,
        }.get(optimizer_type.lower(), optim.Adam)

        if self.shared_policy:
            if isinstance(model, (list, tuple)):
                self.model = model[0]
            elif isinstance(model, dict):
                self.model = next(iter(model.values()))
            else:
                self.model = model
            self.model.to(self.device)
            self.optimizer = opt_cls(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
            log_model_profile(self.model, algo_name="MAPPO (Shared Policy)", device=device)
        else:
            # Heterogeneous policies per player
            self.models: list[PolicyNet] = []
            self.optimizers: list[optim.Optimizer] = []
            for p in range(self.num_players):
                if isinstance(model, (list, tuple)):
                    m = model[p] if p < len(model) else copy.deepcopy(model[0])
                elif isinstance(model, dict):
                    key = f"player_{p}" if f"player_{p}" in model else list(model.keys())[p]
                    m = model[key]
                else:
                    m = model if p == 0 else copy.deepcopy(model)
                m.to(self.device)
                self.models.append(m)
                self.optimizers.append(opt_cls(m.parameters(), lr=lr, weight_decay=weight_decay))
                log_model_profile(m, algo_name=f"MAPPO (Player {p} Policy)", device=device)
            self.model = self.models[0]

        # Observation encoding function
        self.obs_view_fn = get_obs_view(self.model.obs_view)

        # Vectorized environment
        self.env = VecEnv(
            num_envs=num_envs,
            rules=self.rules,
            auto_reset=True,
            seed=None if kwargs.get("seed") is None else kwargs["seed"] + 1,
        )
        self.env.reset()
        self._check_action_space()

        # Independent recurrent states per player seat: [P][N, hidden_dim]
        self._init_recurrent_states()

        # Per-player trajectory buffers
        self.buffers: list[TrajectoryBuffer] = [
            TrajectoryBuffer(gamma=gamma, gae_lambda=gae_lambda)
            for _ in range(self.num_players)
        ]

        # League opponents: per game, a seat may be played by a frozen
        # snapshot or anchor instead of its learner (see set_league).
        self.league: Any = None
        self._rng = np.random.default_rng(kwargs.get("seed"))
        self._controllers: list[list[Any]] = [
            [None] * self.num_players for _ in range(self.num_envs)
        ]
        # Per seat: each game's latest transition of that seat and the infoset
        # it was decided from. Shaping is filled in at the seat's next decision
        # (gamma * Phi(s_next) - Phi(s), spanning other seats' turns) or at the
        # game's end (-Phi(s)), so the shaping terms telescope over a game.
        self._pending: list[dict[int, tuple[Transition, Any]]] = [
            {} for _ in range(self.num_players)
        ]

    def set_league(self, league: Any) -> None:
        self.league = league

    def _start_episode(self, i: int) -> None:
        """Choose which seats of game ``i`` league opponents play this game."""
        ctrl: list[Any] = [None] * self.num_players
        if self.league is not None:
            for seat in range(self.num_players):
                opp = self.league.sample_opponent()
                if opp is not None:
                    a = copy.copy(opp)
                    a.reset(seat, self.rules, int(self._rng.integers(0, 2**31 - 1)))
                    ctrl[seat] = a
            if all(c is not None for c in ctrl):
                ctrl[int(self._rng.integers(0, self.num_players))] = None
        self._controllers[i] = ctrl

    def _check_action_space(self) -> None:
        """Fail fast when a model's action space disagrees with the ruleset.

        ``ActionLayout.total_actions`` grows with ``num_players`` (the peek- and
        swap-opponent blocks scale with the opponent count), and models default
        to ``num_players=2``. Training a 4-player run with default models would
        otherwise produce a policy head of the wrong width and a silent shape
        mismatch against the environment's legal masks, so the model config must
        carry the same ``num_players`` and ``max_slots`` as the rules.
        """
        from icecream_rl.algos.seat_base import action_space_mismatch

        models = [self.model] if self.shared_policy else self.models
        for p, m in enumerate(models):
            err = action_space_mismatch(m, self.rules)
            if err is not None:
                label = "shared policy" if self.shared_policy else f"player {p} policy"
                raise ValueError(f"{label}: {err}")

    def _init_recurrent_states(self) -> None:
        """Initialize independent recurrent states for each player seat."""
        self.recurrent_states: list[Optional[torch.Tensor]] = []
        for p in range(self.num_players):
            m = self.model if self.shared_policy else self.models[p]
            init_h = m.initial_state(self.num_envs, device=self.device)
            self.recurrent_states.append(init_h)

    def _reset_env_recurrent_states(self, env_idx: int) -> None:
        """Reset recurrent memory for all player seats in a terminated environment."""
        for p in range(self.num_players):
            h = self.recurrent_states[p]
            if h is not None and isinstance(h, torch.Tensor):
                h[env_idx].zero_()

    def _adjust_lr_and_entropy(self) -> float:
        """Update learning rates and entropy coefficient according to schedule."""
        progress = min(1.0, float(self.total_steps) / max(1, self.max_total_steps))

        if self.lr_schedule == "linear_decay":
            current_lr = self.base_lr * (1.0 - progress)
        elif self.lr_schedule == "cosine":
            # float(): a NumPy scalar in the optimizer state makes the checkpoint
            # unreadable by torch.load, which only unpickles plain types.
            current_lr = float(self.base_lr * 0.5 * (1.0 + np.cos(np.pi * progress)))
        else:
            current_lr = self.base_lr

        optimizers = [self.optimizer] if self.shared_policy else self.optimizers
        for opt in optimizers:
            for param_group in opt.param_groups:
                param_group["lr"] = current_lr

        current_ce = self.c_e_start + progress * (self.c_e_end - self.c_e_start)
        return float(current_ce)

    def collect_rollouts(self) -> None:
        """Collect simultaneous rollouts across all seats with isolated recurrent memory."""
        # Each seat's decision held over from the last rollout (its game was
        # still running) starts this one; see TrajectoryBuffer.hold_open_tails.
        for buf in self.buffers:
            buf.begin_rollout()

        # Held-over decisions stay in self._pending (the same objects), so a
        # terminal outcome reaches every seat that played the finished game.

        if self.shared_policy:
            self.model.eval()
        else:
            for m in self.models:
                m.eval()

        prev_infos = self.env.infosets()

        for _ in range(self.rollout_steps):
            curr_seats = self.env.current_players()  # [num_envs]
            masks = self.env.legal_masks()  # [num_envs, total_actions]
            infos = self.env.infosets()

            obs_data = self.obs_view_fn(infos)
            masks_t = torch.from_numpy(masks).bool().to(self.device)

            if self.model.obs_view == "flat" and not isinstance(obs_data, torch.Tensor):
                obs_t = torch.from_numpy(obs_data).float().to(self.device)
            elif self.model.obs_view == "tokens":
                obs_t = obs_data.to(self.device)
            else:
                obs_t = obs_data

            actions = np.zeros(self.num_envs, dtype=np.int32)
            logprobs = np.zeros(self.num_envs, dtype=np.float32)
            values = np.zeros(self.num_envs, dtype=np.float32)
            old_h_states: list[Optional[np.ndarray]] = [None] * self.num_envs

            # Privileged state and belief targets of the position each learner
            # seat decides in, taken before the step: afterwards the game holds
            # the result of the action, or a fresh deal if the action ended it.
            # The critic reads the privileged state during the rollout too, so
            # the values GAE uses come from the function the update trains.
            priv_np = np.zeros((self.num_envs, PRIV_DIM), dtype=np.float32)
            belief_pre: list[Optional[np.ndarray]] = [None] * self.num_envs
            for i in range(self.num_envs):
                if self._controllers[i][curr_seats[i]] is None:
                    g_instance = self.env.batch_game.games[i]
                    priv_np[i] = encode_privileged_state(g_instance, seat=int(curr_seats[i]))
                    belief_pre[i] = extract_belief_targets(g_instance, seat=int(curr_seats[i]))
            priv_t = torch.from_numpy(priv_np).to(self.device)

            with torch.no_grad():
                if self.shared_policy:
                    # Assemble the acting seat's isolated hidden state for each environment
                    has_rec = self.recurrent_states[0] is not None
                    if has_rec:
                        acting_h = torch.stack(
                            [self.recurrent_states[curr_seats[i]][i] for i in range(self.num_envs)],
                            dim=0,
                        )
                    else:
                        acting_h = None

                    out: PolicyOutput = self.model(
                        obs_t, acting_h, masks_t, privileged=priv_t
                    )

                    # Update only the acting player's recurrent state for each env
                    if has_rec and out.state is not None:
                        for i in range(self.num_envs):
                            seat = curr_seats[i]
                            if self._controllers[i][seat] is not None:
                                continue  # an opponent moves; the learner's memory stays put
                            old_h_states[i] = acting_h[i].cpu().numpy()
                            self.recurrent_states[seat][i] = out.state[i]

                    logits = out.logits
                    if out.value is not None:
                        values = out.value.cpu().numpy()
                else:
                    # Heterogeneous: group envs by acting player
                    logits = torch.zeros((self.num_envs, masks.shape[1]), device=self.device)
                    for p in range(self.num_players):
                        p_env_indices = [i for i, s in enumerate(curr_seats) if s == p]
                        if not p_env_indices:
                            continue
                        p_indices_t = torch.tensor(p_env_indices, dtype=torch.long, device=self.device)
                        p_obs = obs_t[p_indices_t] if not isinstance(obs_t, TokensBatch) else obs_t.index_select(p_indices_t)
                        p_masks = masks_t[p_indices_t]

                        p_h = (
                            self.recurrent_states[p][p_indices_t]
                            if self.recurrent_states[p] is not None
                            else None
                        )
                        p_out: PolicyOutput = self.models[p](
                            p_obs, p_h, p_masks, privileged=priv_t[p_indices_t]
                        )

                        logits[p_indices_t] = p_out.logits
                        if p_out.value is not None:
                            values[p_env_indices] = p_out.value.cpu().numpy()

                        if self.recurrent_states[p] is not None and p_out.state is not None:
                            for idx_in_sub, env_idx in enumerate(p_env_indices):
                                if self._controllers[env_idx][p] is not None:
                                    continue  # an opponent moves; the learner's memory stays put
                                old_h_states[env_idx] = p_h[idx_in_sub].cpu().numpy()
                                self.recurrent_states[p][env_idx] = p_out.state[idx_in_sub]

                # Sample actions from legal action distributions
                for i in range(self.num_envs):
                    legal = np.flatnonzero(masks[i])
                    if len(legal) == 0:
                        actions[i] = 0
                        logprobs[i] = 0.0
                        continue
                    l_i = logits[i, legal]
                    dist = torch.distributions.Categorical(logits=l_i)
                    choice_idx = dist.sample()
                    actions[i] = legal[choice_idx.item()]
                    logprobs[i] = dist.log_prob(choice_idx).item()

            # Seats held by league opponents this game are played by them.
            for i in range(self.num_envs):
                ctrl = self._controllers[i][curr_seats[i]]
                if ctrl is not None:
                    actions[i] = int(ctrl.act_player(infos[i], masks[i]))

            # Advance environments
            step_res = self.env.step(actions)
            self.total_steps += self.num_envs
            next_infos = self.env.infosets()

            # Record transitions for all active seats simultaneously
            for i in range(self.num_envs):
                seat = curr_seats[i]
                is_done = step_res.dones[i]
                for ctrl in self._controllers[i]:
                    if ctrl is not None:
                        for ev in step_res.events[i]:
                            ctrl.observe(ev)

                if self._controllers[i][seat] is not None:
                    # A league opponent made this move: nothing to learn from it.
                    if is_done:
                        self._credit_terminal_to_all_seats(
                            env_idx=i, returns=step_res.returns[i], acting_seat=seat
                        )
                        self._reset_env_recurrent_states(i)
                        self._start_episode(i)
                    continue

                # Close this seat's previous decision in this game: shaping
                # from that decision point to this one, from its own view.
                prev = self._pending[seat].pop(i, None)
                if prev is not None:
                    prev[0].reward += compute_shaped_reward(prev[1], infos[i], gamma=self.gamma)
                reward = 0.0
                if is_done:
                    # Final relative reward (lower game score is better), plus
                    # the closing -Phi(s) shaping term.
                    reward = compute_final_reward(
                        step_res.returns[i], seat=seat
                    ) + compute_terminal_shaping(infos[i])

                priv_vec = priv_np[i]
                b_targets = belief_pre[i]

                single_obs = (
                    obs_data[i]
                    if not isinstance(obs_data, TokensBatch)
                    else self.obs_view_fn(infos[i])
                )

                self.buffers[seat].add(
                    Transition(
                        obs=single_obs,
                        mask=masks[i],
                        action=actions[i],
                        logprob=logprobs[i],
                        value=values[i],
                        reward=reward,
                        done=is_done,
                        state=old_h_states[i],
                        belief_target=b_targets,
                        privileged=priv_vec,
                        env_idx=i,
                    )
                )
                if not is_done:
                    self._pending[seat][i] = (self.buffers[seat].transitions[-1], infos[i])

                # Reset recurrent state on terminal step for all seats in this env
                if is_done:
                    self._credit_terminal_to_all_seats(
                        env_idx=i, returns=step_res.returns[i], acting_seat=seat
                    )
                    self._reset_env_recurrent_states(i)
                    self._start_episode(i)

            prev_infos = next_infos

    def _collate_obs(self, obs_list: list[Any], obs_view: str) -> Any:
        """Batch a list of per-step observations into model input."""
        if obs_view == "flat":
            return torch.from_numpy(np.stack(obs_list, axis=0)).float().to(self.device)
        if obs_view == "tokens":
            return TokensBatch(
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
        return obs_list

    def _credit_terminal_to_all_seats(
        self, env_idx: int, returns: np.ndarray, acting_seat: int
    ) -> None:
        """Credit a finished game's outcome to every seat that played in it.

        Only one seat acts on the step that ends a game, so without this the
        other seats never observe the result: their final transition carries a
        shaping reward and ``done=False``, which both loses the outcome signal
        and lets GAE bootstrap across the episode boundary. With four seats that
        means three of them learn almost nothing from each game's result.

        The acting seat is skipped because ``collect_rollouts`` has already
        given it the terminal reward.
        """
        for p in range(self.num_players):
            prev = self._pending[p].pop(env_idx, None)
            if prev is None:
                # This seat has no open decision in this game (it acted on
                # the final step, never acted, or is a league opponent).
                continue
            tr, info = prev
            tr.reward += compute_final_reward(returns, seat=p) + compute_terminal_shaping(info)
            tr.done = True

    def train_step(self) -> dict[str, float]:
        """Execute one simultaneous rollout and multi-agent PPO update."""
        self.collect_rollouts()

        total_transitions = sum(len(b) for b in self.buffers)
        if total_transitions == 0:
            return {"loss": 0.0}

        current_ce = self._adjust_lr_and_entropy()

        if self.shared_policy:
            return self._train_step_shared(current_ce)
        else:
            return self._train_step_heterogeneous(current_ce)

    def _train_step_shared(self, current_ce: float) -> dict[str, float]:
        """Compute PPO update across combined transitions from all player seats."""
        all_transitions: list[Transition] = []
        # One trajectory per seat per environment, for carrying recurrent memory.
        seq_keys: list[tuple[int, Any]] = []
        all_advantages: list[np.ndarray] = []
        all_returns: list[np.ndarray] = []

        for p in range(self.num_players):
            buf = self.buffers[p]
            # Games still in progress: keep the seat's last decision for the
            # next rollout and bootstrap the earlier ones from its value.
            buf.hold_open_tails()
            if len(buf) == 0:
                continue
            adv, ret = buf.compute_gae()
            all_transitions.extend(buf.transitions)
            seq_keys.extend((p, tr.env_idx) for tr in buf.transitions)
            all_advantages.append(adv)
            all_returns.append(ret)

        if not all_transitions:
            return {"loss": 0.0, "steps": float(self.total_steps)}

        adv_concat = np.concatenate(all_advantages, axis=0)
        ret_concat = np.concatenate(all_returns, axis=0)

        adv_tensor = torch.from_numpy(adv_concat).float().to(self.device)
        ret_tensor = torch.from_numpy(ret_concat).float().to(self.device)

        if len(adv_tensor) > 1:
            adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)

        self.model.train()
        batch_actions = torch.tensor(
            [tr.action for tr in all_transitions], dtype=torch.int64, device=self.device
        )
        batch_old_logprobs = torch.tensor(
            [tr.logprob for tr in all_transitions], dtype=torch.float32, device=self.device
        )
        batch_old_values = torch.tensor(
            [tr.value for tr in all_transitions], dtype=torch.float32, device=self.device
        )
        batch_masks = torch.from_numpy(
            np.stack([tr.mask for tr in all_transitions], axis=0)
        ).bool().to(self.device)

        obs_list = [tr.obs for tr in all_transitions]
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
            np.stack([tr.privileged for tr in all_transitions], axis=0)
        ).float().to(self.device)

        batch_belief_targets = torch.from_numpy(
            np.stack([tr.belief_target for tr in all_transitions], axis=0)
        ).long().to(self.device)

        use_keys = not any(tr.env_idx is None for tr in all_transitions)
        mb_split_keys = seq_keys if use_keys else [None] * len(all_transitions)
        total_loss = 0.0
        total_pi_loss = 0.0
        total_val_loss = 0.0
        total_kl = 0.0
        n_updates = 0
        stop = False

        for _ in range(self.epochs):
            for mb in trajectory_minibatches(mb_split_keys, self.num_minibatches, self._rng):
                idx = torch.as_tensor(mb, dtype=torch.long, device=self.device)
                mb_list = mb.tolist()
                # Recurrent memory is carried along each seat's game as in the rollout.
                out: PolicyOutput = sequence_forward(
                    self.model, _rows(batch_obs, idx), batch_masks[idx], batch_priv[idx],
                    [all_transitions[i] for i in mb_list],
                    keys=[seq_keys[i] for i in mb_list] if use_keys else None,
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

                # Clipped policy loss
                ratios = torch.exp(new_logprobs - mb_old_lp)
                surr1 = ratios * mb_adv
                surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                pi_loss = -torch.min(surr1, surr2).mean()

                # Centralized Value loss with optional clipping
                if self.clip_val_loss:
                    v_clipped = mb_old_v + torch.clamp(
                        out.value - mb_old_v, -self.clip_eps, self.clip_eps
                    )
                    vf_loss1 = (out.value - mb_ret) ** 2
                    vf_loss2 = (v_clipped - mb_ret) ** 2
                    val_loss = 0.5 * torch.max(vf_loss1, vf_loss2).mean()
                else:
                    val_loss = 0.5 * nn.MSELoss()(out.value, mb_ret)

                # Auxiliary belief loss if supported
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
            "p0_samples": float(len(self.buffers[0])),
            "p1_samples": float(len(self.buffers[1])) if self.num_players > 1 else 0.0,
        }

    # League hooks (OnPolicyLeagueMixin). A league member is one agent, so
    # only the shared-policy form joins; each seat it holds keeps its own
    # buffer, as in self-play, and the update is the shared one.

    def _league_model(self) -> PolicyNet:
        if not self.shared_policy:
            raise ValueError("MAPPO joins a league only with shared_policy: true")
        return self.model

    def _league_clear(self) -> None:
        for buf in self.buffers:
            buf.begin_rollout()

    def _league_reset(self) -> None:
        for buf in self.buffers:
            buf.clear()
        for d in self._pending:
            d.clear()

    def _league_add(self, seat: int, env: int, tr: Transition) -> None:
        tr.env_idx = env
        self.buffers[seat].add(tr)

    def _league_size(self) -> int:
        return sum(len(b) for b in self.buffers)

    def _league_update(self, current_ce: float) -> dict[str, float]:
        return self._train_step_shared(current_ce)

    def _train_step_heterogeneous(self, current_ce: float) -> dict[str, float]:
        """Update each player's model independently on its own trajectory buffer."""
        losses: list[float] = []
        per_seat: dict[str, float] = {}
        for p in range(self.num_players):
            buf = self.buffers[p]
            buf.hold_open_tails()  # see _train_step_shared
            per_seat[f"p{p}_samples"] = float(len(buf))
            if len(buf) == 0:
                continue
            per_seat[f"p{p}_reward"] = float(
                np.mean([tr.reward for tr in buf.transitions])
            )
            adv, ret = buf.compute_gae()
            adv_t = torch.from_numpy(adv).float().to(self.device)
            ret_t = torch.from_numpy(ret).float().to(self.device)
            if len(adv_t) > 1:
                adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            m = self.models[p]
            opt = self.optimizers[p]
            m.train()

            b_actions = torch.tensor([tr.action for tr in buf.transitions], dtype=torch.int64, device=self.device)
            b_old_lp = torch.tensor([tr.logprob for tr in buf.transitions], dtype=torch.float32, device=self.device)
            b_old_v = torch.tensor([tr.value for tr in buf.transitions], dtype=torch.float32, device=self.device)
            b_masks = torch.from_numpy(np.stack([tr.mask for tr in buf.transitions], axis=0)).bool().to(self.device)
            b_priv = torch.from_numpy(np.stack([tr.privileged for tr in buf.transitions], axis=0)).float().to(self.device)
            b_belief = torch.from_numpy(
                np.stack([tr.belief_target for tr in buf.transitions], axis=0)
            ).long().to(self.device)

            b_obs = self._collate_obs([tr.obs for tr in buf.transitions], m.obs_view)

            seat_losses: list[float] = []
            seat_pi: list[float] = []
            seat_val: list[float] = []
            seat_ent: list[float] = []
            seat_kl: list[float] = []
            seat_steps = 0
            stop = False
            keys = [tr.env_idx for tr in buf.transitions]
            for _ in range(self.epochs):
                for mb in trajectory_minibatches(keys, self.num_minibatches, self._rng):
                    idx = torch.as_tensor(mb, dtype=torch.long, device=self.device)
                    out = sequence_forward(
                        m, _rows(b_obs, idx), b_masks[idx], b_priv[idx],
                        [buf.transitions[i] for i in mb.tolist()],
                    )
                    mb_actions = b_actions[idx]
                    mb_old_lp = b_old_lp[idx]
                    mb_old_v = b_old_v[idx]
                    mb_adv = adv_t[idx]
                    mb_ret = ret_t[idx]
                    mb_belief = b_belief[idx]
                    dist = torch.distributions.Categorical(logits=out.logits)
                    new_lp = dist.log_prob(mb_actions)
                    ratios = torch.exp(new_lp - mb_old_lp)
                    surr1 = ratios * mb_adv
                    surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                    pi_loss = -torch.min(surr1, surr2).mean()
                    entropy = dist.entropy().mean()
                    if self.clip_val_loss:
                        v_clipped = mb_old_v + torch.clamp(
                            out.value - mb_old_v, -self.clip_eps, self.clip_eps
                        )
                        val_loss = 0.5 * torch.max(
                            (out.value - mb_ret) ** 2, (v_clipped - mb_ret) ** 2
                        ).mean()
                    else:
                        val_loss = 0.5 * nn.MSELoss()(out.value, mb_ret)
                    aux_losses = m.aux_losses(out, {"belief": mb_belief})
                    belief_loss = aux_losses.get("belief", torch.tensor(0.0, device=self.device))
                    loss = (
                        pi_loss + self.c_v * val_loss + self.c_b * belief_loss
                        - current_ce * entropy
                    )

                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), self.max_grad_norm)
                    opt.step()
                    losses.append(loss.item())
                    seat_losses.append(loss.item())
                    seat_pi.append(pi_loss.item())
                    seat_val.append(val_loss.item())
                    seat_ent.append(entropy.item())
                    with torch.no_grad():
                        kl = approx_kl(new_lp, mb_old_lp).item()
                    seat_kl.append(kl)
                    seat_steps += 1
                    if self.target_kl is not None and kl > 1.5 * self.target_kl:
                        stop = True
                        break
                if stop:
                    break

            per_seat[f"p{p}_loss"] = float(np.mean(seat_losses))
            per_seat[f"p{p}_policy_loss"] = float(np.mean(seat_pi))
            per_seat[f"p{p}_value_loss"] = float(np.mean(seat_val))
            per_seat[f"p{p}_entropy"] = float(np.mean(seat_ent))
            per_seat[f"p{p}_approx_kl"] = float(np.mean(seat_kl))
            per_seat[f"p{p}_grad_steps"] = float(seat_steps)

        metrics = {
            "loss": float(np.mean(losses)) if losses else 0.0,
            "lr": self.optimizers[0].param_groups[0]["lr"],
            "entropy_coeff": current_ce,
            "steps": float(self.total_steps),
        }
        metrics.update(per_seat)
        return metrics

    def save_checkpoint(self, path: str) -> CheckpointManifest:
        """Save network weights and comprehensive manifest with architecture & hparams."""
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        model_summary = get_model_summary(self.model)

        manifest = CheckpointManifest(
            model_name=self.model.__class__.__name__,
            config=self.model_cfg or model_summary,
            obs_view=self.model.obs_view,
            icecream_version=icecream_ver,
            action_layout_version=ACTION_LAYOUT_VERSION,
            infoset_schema_version=INFOSET_SCHEMA_VERSION,
            rules_hash=self.rules.rule_hash(),
            total_steps=self.total_steps,
            algo_name="mappo",
            hparams={
                "shared_policy": self.shared_policy,
                "num_envs": self.num_envs,
                "rollout_steps": self.rollout_steps,
                "base_lr": self.base_lr,
                "lr_schedule": self.lr_schedule,
                "epochs": self.epochs,
                "num_minibatches": self.num_minibatches,
                "target_kl": self.target_kl,
                "clip_eps": self.clip_eps,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
            },
        )

        save_dict: dict[str, Any] = {
            "manifest": manifest.to_dict(),
            "model_state_dict": self.model.state_dict(),
        }

        if self.shared_policy:
            save_dict["optimizer_state_dict"] = self.optimizer.state_dict()
        else:
            save_dict["models_state_dict"] = [m.state_dict() for m in self.models]
            if self.seat_model_cfgs is not None:
                save_dict["seat_model_cfgs"] = self.seat_model_cfgs
            save_dict["optimizers_state_dict"] = [opt.state_dict() for opt in self.optimizers]
            # Kept for backward compatibility with readers that expect a single
            # optimizer entry; seat 0's optimizer is the canonical stand-in.
            save_dict["optimizer_state_dict"] = self.optimizers[0].state_dict()

        torch.save(save_dict, path)
        return manifest

    def load_checkpoint(self, path: str) -> None:
        """Load checkpoint weights and verify compatibility.

        Restores every seat's policy and optimizer in heterogeneous mode. A
        checkpoint written by a shared-policy run can be loaded into a
        heterogeneous trainer, which broadcasts the single policy to all seats
        so they start from a common initialization and then diverge.
        """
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
                f"current ruleset {self.rules.rule_hash()}. The action space and "
                "observation layout depend on the ruleset, so these weights "
                "cannot be resumed under different rules."
            )

        if self.shared_policy:
            self.model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        else:
            per_seat = ckpt.get("models_state_dict")
            if per_seat is None:
                # Shared-policy checkpoint: broadcast to every seat.
                for m in self.models:
                    m.load_state_dict(ckpt["model_state_dict"])
            else:
                if len(per_seat) != len(self.models):
                    raise ValueError(
                        f"Checkpoint holds {len(per_seat)} seat policies but this "
                        f"trainer has {len(self.models)}. num_players must match "
                        "the run being resumed."
                    )
                for m, sd in zip(self.models, per_seat):
                    m.load_state_dict(sd)

            opt_states = ckpt.get("optimizers_state_dict")
            if opt_states is not None and len(opt_states) == len(self.optimizers):
                for opt, sd in zip(self.optimizers, opt_states):
                    opt.load_state_dict(sd)

        self.total_steps = manifest.get("total_steps", 0)
