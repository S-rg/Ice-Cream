"""Learning targets (slow: minutes each). Run with ``pytest -m slow``."""

from __future__ import annotations

import pytest

from functools import partial

from tabletop_games.kuhn_poker import KuhnPoker
from tabletop_games.tictactoe import TicTacToe
from tabletop_rl.agents import build_agent
from tabletop_rl.arena import Arena, SnapshotPool, evaluate
from tabletop_rl.core.registry import game_factory
from tabletop_rl.learners import A2C, MAPPO, PPO, AlphaZero
from tabletop_rl.models import CNN, MLP, ActorCritic, Critic, ValueVector
from tabletop_rl.players import Random

TTT = game_factory("tictactoe")

pytestmark = pytest.mark.slow

POOL = SnapshotPool(anchors=[Random()], snapshot_every=10_000, max_snapshots=20)
ARENAS = {
    "ppo": Arena(TicTacToe, PPO(model=MLP(hidden=[128, 128]), lr=1e-3, num_envs=32, rollout_steps=32),
                 seed=0, max_steps=300_000, opponents=POOL),
    "a2c": Arena(TicTacToe, A2C(model=MLP(hidden=[128, 128])), seed=0, max_steps=600_000, opponents=POOL),
}


def _train(arena):
    tr = arena.build(device="cpu").trainer
    while tr.total_steps < arena.max_steps:
        tr.train_step()
    return tr


@pytest.mark.parametrize("algo", sorted(ARENAS))
def test_actor_critic_beats_random_at_tictactoe(algo):
    agent = _train(ARENAS[algo]).eval_agents()[0]
    agent.temperature = 0
    assert evaluate(TTT, [agent, "random"], deals=300, seed=1).win_rate[0] > 0.9


def test_alphazero_never_loses_to_minimax(tmp_path):
    net = ActorCritic(encoder=CNN(channels=32, res_blocks=2), critic=Critic(heads=[ValueVector()]))
    tr = _train(Arena(TicTacToe, AlphaZero(model=net, simulations=32, num_envs=32, temperature_moves=4),
                      seed=0, max_steps=40_000))
    path = str(tmp_path / "az.pt")
    tr.save_checkpoint(path)
    az = build_agent({"name": "mcts", "simulations": 64, "net": f"ckpt:{path}"})
    r = evaluate(TTT, [az, "minimax"], deals=50)
    assert r.mean_return[0] >= -1e-9  # draws or better


def test_mappo_beats_random_at_three_player_kuhn():
    game = partial(KuhnPoker, num_players=3)
    arena = Arena(game, MAPPO(model=MLP(hidden=[64, 64]), num_envs=32, rollout_steps=16, lr=1e-3),
                  seed=0, max_steps=200_000, opponents=POOL)
    agent = _train(arena).eval_agents()[0]
    r = evaluate(game, [agent, "random", "random"], deals=2000, seed=1)
    assert r.mean_return[0] > 0.05  # about 0.1 on every seed tried; 0.05 is ~2 standard errors below


def test_search_over_ppo_beats_raw_ppo_at_connect_four(tmp_path):
    from tabletop_rl.algos import build_trainer

    mk = game_factory("connect_four")
    tr = build_trainer({"name": "ppo", "lr": 5e-4, "num_envs": 32, "rollout_steps": 32}, mk, seed=0,
                       model={"encoder": {"type": "cnn", "channels": 32, "res_blocks": 2}})
    while tr.total_steps < 150_000:
        tr.train_step()
    path = str(tmp_path / "ppo.pt")
    tr.save_checkpoint(path)
    r = evaluate(mk, [build_agent({"name": "mcts", "simulations": 100, "net": f"ckpt:{path}"}),
                      build_agent(f"ckpt:{path}")], deals=30)
    assert r.win_rate[0] > 0.65
