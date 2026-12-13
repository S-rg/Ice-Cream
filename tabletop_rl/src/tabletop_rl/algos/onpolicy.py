"""Actor-critic policy optimisation: PPO, A2C and MAPPO.

One implementation, three registered names with different defaults:

- ``ppo``: one network for every seat the learner holds; clipped surrogate objective.
- ``a2c``: the plain policy-gradient objective, one gradient pass per rollout, no value clipping.
- ``mappo``: PPO with a centralised critic (the critic also reads the game's
  ``state_observation`` when the game has one) and ``shared_policy: false`` for one
  independent network, optimiser and buffer per seat.

Every part of the network is swappable through the ``model`` config (see
:mod:`tabletop_rl.nn.actor_critic`); recurrent models are trained with their
memory carried along each trajectory (truncated BPTT). Learning from opponents
other than itself comes from :meth:`set_opponents` / the ``league:`` config.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from tabletop_rl.algos.base import seat_array, GameLearner, build_models, load_policy_weights, neural_policy
from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.core.game import capabilities_of
from tabletop_rl.core.spaces import collate, index_obs
from tabletop_rl.rollout.buffer import TrajectoryBuffer, Transition
from tabletop_rl.rollout.recurrent import approx_kl, sequence_forward, trajectory_minibatches

OPTIMIZERS = {"adam": optim.Adam, "adamw": optim.AdamW, "rmsprop": optim.RMSprop, "sgd": optim.SGD}


def make_optimizer(name: str, params, lr: float, weight_decay: float = 0.0):
    try:
        return OPTIMIZERS[name.lower()](params, lr=lr, weight_decay=weight_decay)
    except KeyError:
        raise ValueError(f"Unknown optimizer {name!r}; choose from {sorted(OPTIMIZERS)}") from None


def schedule_lr(base: float, kind: str, progress: float) -> float:
    if kind == "linear_decay":
        return base * (1.0 - progress)
    if kind == "cosine":
        return float(base * 0.5 * (1.0 + np.cos(np.pi * progress)))
    if kind == "constant":
        return base
    raise ValueError(f"Unknown lr_schedule {kind!r}")


@register_trainer("ppo")
class PPOTrainer(GameLearner):
    algo_name = "ppo"
    seat_batched = True
    eval_temperature = 1.0  # a stochastic policy is evaluated by sampling it
    objective = "ppo"

    def __init__(
        self,
        make_game,
        model: Optional[dict[str, Any]] = None,
        seat_model_cfgs: Optional[Sequence[dict[str, Any]]] = None,
        shared_policy: bool = True,
        num_envs: int = 16,
        rollout_steps: int = 64,
        lr: float = 3e-4,
        lr_schedule: str = "constant",
        optimizer_type: str = "adam",
        weight_decay: float = 0.0,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        clip_val_loss: Optional[bool] = None,
        c_v: float = 0.5,
        c_aux: float = 1.0,
        c_e: float = 0.01,
        c_e_end: Optional[float] = None,
        epochs: Optional[int] = None,
        num_minibatches: int = 4,
        target_kl: Optional[float] = 0.02,
        max_grad_norm: float = 0.5,
        privileged_critic: Optional[bool] = None,
        normalize_advantage: Optional[bool] = None,
        **kw: Any,
    ) -> None:
        super().__init__(make_game, shared_policy=shared_policy, num_envs=num_envs, rollout_steps=rollout_steps, **kw)
        a2c = self.objective == "a2c"
        self.lr, self.lr_schedule = float(lr), lr_schedule
        self.gamma, self.gae_lambda, self.clip_eps = float(gamma), float(gae_lambda), float(clip_eps)
        self.clip_val_loss = (not a2c) if clip_val_loss is None else bool(clip_val_loss)
        self.c_v, self.c_aux = float(c_v), float(c_aux)
        self.c_e_start = float(c_e)
        self.c_e_end = float(c_e if c_e_end is None else c_e_end)
        self.epochs = (1 if a2c else 4) if epochs is None else int(epochs)
        self.num_minibatches = 1 if a2c else int(num_minibatches)
        self.target_kl = None if a2c else target_kl
        self.max_grad_norm = float(max_grad_norm)
        # Per-batch advantage normalisation suits PPO's large batches; A2C's small
        # ones make it noisy, so A2C leaves advantages as they are by default.
        self.normalize_advantage = (not a2c) if normalize_advantage is None else bool(normalize_advantage)
        self.optimizer_type, self.weight_decay = optimizer_type, float(weight_decay)

        caps = capabilities_of(make_game())
        if privileged_critic is None:
            privileged_critic = self.algo_name == "mappo" and "state_observation" in caps and \
                self.spec.privileged_space is not None
        default = {"critic": {"encoder": "shared", "heads": [{"type": "value", "privileged": bool(privileged_critic)}]}}
        self.model_cfg = dict(model or {})
        self.seat_model_cfgs = list(seat_model_cfgs) if seat_model_cfgs else None
        self.models = build_models(self.spec, self.model_cfg, self.num_learners, self.seat_model_cfgs, default)
        for m in self.models:
            m.to(self.device)
            if not any(k in ("value", "value_vector") for k in getattr(m, "critic_kinds", ["value"])):
                raise ValueError(f"{self.algo_name} needs a critic with a value or value_vector head")
        self.model = self.models[0]
        self.optimizers = [make_optimizer(optimizer_type, m.parameters(), self.lr, self.weight_decay)
                           for m in self.models]
        self.buffers = [TrajectoryBuffer(self.gamma, self.gae_lambda) for _ in self.models]
        self._use_priv = [any(getattr(m, "critic_privileged", [])) for m in self.models]
        self._use_aux = [bool(getattr(m, "aux_cfg", {})) and "aux_targets" in caps for m in self.models]
        self._h: dict[tuple[int, int], torch.Tensor] = {}
        self.finish_init()

    # ------------------------------------------------------------ learner interface

    def bind_envs(self, num_envs: int) -> None:
        self._h = {}
        for b in self.buffers:
            b.clear()

    def on_episode_start(self, env: int, learner_seats: list[int]) -> None:
        for seat in range(self.num_players):
            self._h.pop((env, seat), None)

    def begin_collect(self) -> None:
        for b in self.buffers:
            b.begin_rollout()

    def policy_fn(self, seat, idxs, obs, masks, ctx):
        seats = seat_array(seat, len(idxs))
        k = self.learner_of(int(seats[0]))  # every seat of one call belongs to one learner
        model = self.models[k]
        if model.training:
            model.eval()
        obs_t = collate(self.spec.obs_space, obs, self.device)
        masks_t = torch.as_tensor(masks, dtype=torch.bool, device=self.device)
        h0 = model.initial_state(1, self.device)
        h = (torch.stack([self._h.get((i, int(s)), h0[0]) for i, s in zip(idxs, seats)])
             if h0 is not None else None)
        priv = (np.stack([ctx.game(i).state_observation() for i in idxs]).astype(np.float32)
                if self._use_priv[k] else None)
        aux = [ctx.game(i).aux_targets(int(s)) for i, s in zip(idxs, seats)] if self._use_aux[k] else None
        with self.precision.infer():
            out = model(obs_t, h, masks_t, None if priv is None else torch.as_tensor(priv, device=self.device))
            dist = torch.distributions.Categorical(logits=out.logits.float())
            act = dist.sample()
            logp = dist.log_prob(act)
        # One device-to-host copy for everything the rollout keeps.
        packed = torch.stack([act.float(), logp, out.value.float()]).cpu().numpy()
        acts = packed[0].astype(np.int64)
        h_np = h.cpu().numpy() if h is not None else None
        metas = []
        for j, (i, s) in enumerate(zip(idxs, seats)):
            if h is not None and out.state is not None:
                self._h[(i, int(s))] = out.state[j].float()  # fp32 whatever autocast produced
            metas.append({
                "logprob": float(packed[1, j]),
                "value": float(packed[2, j]),
                "state": h_np[j] if h_np is not None else None,
                "privileged": priv[j] if priv is not None else None,
                "aux": aux[j] if aux is not None else None,
            })
        return acts, metas

    def emit(self, t) -> None:
        m = t.meta
        self.buffers[self.learner_of(t.seat)].add(Transition(
            obs=t.obs, mask=t.mask, action=int(t.action), logprob=m["logprob"], value=m["value"],
            reward=self.reward(t, self.gamma), done=bool(t.done), state=m["state"], aux_targets=m["aux"],
            privileged=m["privileged"], env_idx=t.env * self.num_players + t.seat,
        ))

    def end_collect(self) -> dict[str, float]:
        progress = min(1.0, self.total_steps / max(1, self.max_total_steps))
        lr = schedule_lr(self.lr, self.lr_schedule, progress)
        ce = self.c_e_start + progress * (self.c_e_end - self.c_e_start)
        metrics: dict[str, float] = {"lr": lr, "entropy_coeff": ce, "steps": float(self.total_steps)}
        for k in range(self.num_learners):
            for g in self.optimizers[k].param_groups:
                g["lr"] = lr
            res = self._update(k, ce)
            prefix = "" if self.num_learners == 1 else f"seat{k}/"
            metrics.update({prefix + n: v for n, v in res.items()})
        return metrics

    # ------------------------------------------------------------ update

    def _policy_loss(self, new_lp, old_lp, adv):
        if self.objective == "a2c":
            return -(new_lp * adv).mean()
        ratio = torch.exp(new_lp - old_lp)
        return -torch.min(ratio * adv, torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv).mean()

    def _update(self, k: int, ce: float) -> dict[str, float]:
        buf, model, opt = self.buffers[k], self.models[k], self.optimizers[k]
        buf.hold_open_tails()
        trs = buf.transitions
        if not trs:
            return {}
        adv, ret = buf.compute_gae()
        dev = self.device
        adv_t = torch.as_tensor(adv, device=dev)
        if self.normalize_advantage and len(adv_t) > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.as_tensor(ret, device=dev)
        acts = torch.as_tensor([t.action for t in trs], dtype=torch.long, device=dev)
        old_lp = torch.as_tensor([t.logprob for t in trs], dtype=torch.float32, device=dev)
        old_v = torch.as_tensor([t.value for t in trs], dtype=torch.float32, device=dev)
        masks = torch.as_tensor(np.stack([t.mask for t in trs]), dtype=torch.bool, device=dev)
        obs = collate(self.spec.obs_space, [t.obs for t in trs], dev)
        priv = (torch.as_tensor(np.stack([t.privileged for t in trs]), dtype=torch.float32, device=dev)
                if self._use_priv[k] else None)
        aux_t = None
        if self._use_aux[k]:
            names = trs[0].aux_targets.keys()
            aux_t = {n: torch.as_tensor(np.stack([t.aux_targets[n] for t in trs]), device=dev) for n in names}
        keys = [t.env_idx for t in trs]
        model.train()
        tot = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "aux_loss": 0.0}
        n_upd, stop = 0, False
        for _ in range(self.epochs):
            for mb in trajectory_minibatches(keys, self.num_minibatches, self.rng):
                idx = torch.as_tensor(mb, dtype=torch.long, device=dev)
                with self.precision.autocast():
                    out = sequence_forward(model, index_obs(obs, idx), masks[idx],
                                           priv[idx] if priv is not None else None, [trs[i] for i in mb.tolist()])
                dist = torch.distributions.Categorical(logits=out.logits.float())
                new_lp = dist.log_prob(acts[idx])
                ent = dist.entropy().mean()
                pi_loss = self._policy_loss(new_lp, old_lp[idx], adv_t[idx])
                v = out.value.float()
                if self.clip_val_loss:
                    v_clip = old_v[idx] + torch.clamp(v - old_v[idx], -self.clip_eps, self.clip_eps)
                    v_loss = 0.5 * torch.max((v - ret_t[idx]) ** 2, (v_clip - ret_t[idx]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((v - ret_t[idx]) ** 2).mean()
                aux_loss = torch.zeros((), device=dev)
                if aux_t is not None:
                    parts = model.aux_losses(out, {n: a[idx] for n, a in aux_t.items()})
                    if parts:
                        aux_loss = sum(parts.values())
                loss = pi_loss + self.c_v * v_loss + self.c_aux * aux_loss - ce * ent
                self.precision.step(loss, opt, model.parameters(), self.max_grad_norm)
                with torch.no_grad():
                    kl = float(approx_kl(new_lp, old_lp[idx]))
                for name, val in (("loss", loss), ("policy_loss", pi_loss), ("value_loss", v_loss),
                                  ("entropy", ent), ("aux_loss", aux_loss)):
                    tot[name] += float(val.detach())
                tot["approx_kl"] += kl
                n_upd += 1
                if self.target_kl is not None and kl > 1.5 * self.target_kl:
                    stop = True
                    break
            if stop:
                break
        out = {n: v / max(1, n_upd) for n, v in tot.items()}
        out.update({"grad_steps": float(n_upd), "early_stopped": float(stop), "batch": float(len(trs))})
        return out

    # ------------------------------------------------------------ checkpoints

    def policies(self):
        if self.shared_policy:
            return [neural_policy("policy", self.model, self.eval_temperature)]
        return [neural_policy(f"seat{i}", m, self.eval_temperature) for i, m in enumerate(self.models)]

    def trainer_state(self):
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_trainer_state(self, state, policies):
        load_policy_weights(self.models, policies)
        for o, sd in zip(self.optimizers, state.get("optimizers", [])):
            o.load_state_dict(sd)

    def hparams(self):
        return {"shared_policy": self.shared_policy, "lr": self.lr, "gamma": self.gamma, "epochs": self.epochs,
                "clip_eps": self.clip_eps, "objective": self.objective}


@register_trainer("a2c")
class A2CTrainer(PPOTrainer):
    """One gradient step per small batch, no clipping. The defaults (small, frequent
    batches, RMSprop, a larger entropy bonus) keep the policy from collapsing to
    deterministic play early, which large batches and Adam tend to do."""

    algo_name = "a2c"
    objective = "a2c"

    def __init__(self, make_game, num_envs: int = 16, rollout_steps: int = 8, lr: float = 7e-4,
                 optimizer_type: str = "rmsprop", c_e: float = 0.05, **kw: Any) -> None:
        super().__init__(make_game, num_envs=num_envs, rollout_steps=rollout_steps, lr=lr,
                         optimizer_type=optimizer_type, c_e=c_e, **kw)


@register_trainer("mappo")
class MAPPOTrainer(PPOTrainer):
    algo_name = "mappo"
