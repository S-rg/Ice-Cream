"""Regressions for bugs found in the training-pipeline audit."""

from __future__ import annotations

import numpy as np
import pytest

from icecream import RuleConfig
from icecream_rl.agents.base import Agent, AgentCaps, DecisionContext
from icecream_rl.agents.neural import NeuralAgent
from icecream_rl.agents.search import DeterminizedMCAgent
from icecream_rl.algos.imitation import ImitationTrainer
from icecream_rl.arena.arena import Arena
from icecream_rl.arena.multiplayer import MultiplayerArena
from icecream_rl.agents.registry import build_agent
from icecream_rl.models.registry import build_model
from icecream_rl.obs.flat import FLAT_OBS_DIM, view_flat
from icecream_rl.algos.base import check_flat_obs_version


class _SeatRecorder(Agent):
    """Plays the first legal action and records the seat it believes it holds."""

    caps = AgentCaps(obs_view="raw")

    def __init__(self) -> None:
        self.seats_seen: list[tuple[int, int]] = []

    def act(self, obs, mask: np.ndarray, ctx: DecisionContext) -> int:
        self.seats_seen.append((id(self), self.seat))
        return int(np.flatnonzero(mask)[0])


def test_arena_self_play_keeps_seats_separate():
    agent = _SeatRecorder()
    Arena(rules=RuleConfig(), n_games=2, duplicate_deals=False, seed=0).play(agent, agent)
    # The shallow copy shares the list, so group by instance: each instance
    # must keep its own seat. Before the fix both seats were one object whose
    # seat was overwritten by the second reset.
    by_obj: dict[int, set[int]] = {}
    for obj, seat in agent.seats_seen:
        by_obj.setdefault(obj, set()).add(seat)
    assert by_obj.get(id(agent)) == {0}
    assert sorted(map(tuple, by_obj.values())) == [(0,), (1,)]


@pytest.mark.parametrize("players", [3, 4])
def test_determinized_mc_rollouts_in_multiplayer_games(players):
    rules = RuleConfig(num_players=players, max_slots=4)
    agents = [DeterminizedMCAgent(n_worlds=2, rollout_depth=30)] + [
        build_agent("heuristic") for _ in range(players - 1)
    ]
    names = [f"a{i}" for i in range(players)]
    res = MultiplayerArena(rules=rules, n_deals=1, seed=3).play(agents, names)
    assert res.n_games == players


def test_imitation_teachers_receive_public_events(monkeypatch):
    model = build_model({"name": "flat_mlp", "hidden_dim": 16})
    trainer = ImitationTrainer(model, num_envs=2, rollout_steps=8, batch_size=4, seed=0)
    seen = []
    cls = type(trainer._teachers[0][0])
    orig = cls.observe
    monkeypatch.setattr(cls, "observe", lambda self, ev: (seen.append(ev), orig(self, ev))[1])
    trainer.train_step()
    assert seen


def test_recurrent_neural_agent_is_not_batched():
    rnn = NeuralAgent(model=build_model({"name": "gru_flat", "hidden_dim": 16}))
    assert not rnn.caps.batched
    with pytest.raises(RuntimeError):
        rnn.act_batch(np.zeros((2, FLAT_OBS_DIM), np.float32), np.ones((2, 38), bool))

    ff = NeuralAgent(model=build_model({"name": "flat_mlp", "hidden_dim": 16}))
    assert ff.caps.batched
    acts = ff.act_batch(np.zeros((3, FLAT_OBS_DIM), np.float32), np.ones((3, 38), bool))
    assert acts.shape == (3,)


def _queen_decision_infoset():
    """Play heuristic-vs-heuristic games until someone faces a Queen swap choice."""
    from icecream import Game, Phase

    bots = [build_agent("heuristic"), build_agent("heuristic")]
    for seed in range(200):
        g = Game(RuleConfig())
        g.reset(seed)
        for s, b in enumerate(bots):
            b.reset(s, RuleConfig(), seed)
        while not g.is_terminal:
            info = g.infoset(g.current_player)
            if info.phase == Phase.POWER_Q_DECIDE:
                return info
            g.step(bots[g.current_player].act_player(info, g.legal_mask()))
    pytest.skip("no Queen decision reached")


def test_flat_obs_marks_pending_queen_swap():
    info = _queen_decision_infoset()
    assert info.pending is not None
    own_s, rel_opp, opp_s = info.pending
    single = view_flat(info)
    batch = view_flat([info, info])
    np.testing.assert_array_equal(single, batch[0])
    block = single[-16:].reshape(4, 4)
    assert block.sum() == 2
    assert block[0, own_s] == 1 and block[rel_opp + 1, opp_s] == 1


def test_old_flat_checkpoints_are_rejected():
    cur = {"priv_obs_version": 2}
    with pytest.raises(ValueError, match="observation layout v1"):
        check_flat_obs_version({"obs_view": "flat", **cur})  # pre-version manifest
    with pytest.raises(ValueError, match="observation layout v2"):
        check_flat_obs_version({"obs_view": "flat", "flat_obs_version": 2, **cur})
    check_flat_obs_version({"obs_view": "tokens", **cur})  # token models skip the flat check
    check_flat_obs_version({"obs_view": "flat", "flat_obs_version": 3, **cur})


def test_old_privileged_critic_checkpoints_are_rejected():
    # The 364-float critic input was v1; every neural view reads it.
    for view in ("flat", "tokens"):
        with pytest.raises(ValueError, match="privileged critic layout v1"):
            check_flat_obs_version({"obs_view": view, "flat_obs_version": 3})
