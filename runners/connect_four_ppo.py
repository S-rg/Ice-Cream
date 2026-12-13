"""PPO with a residual CNN on Connect Four, against a snapshot league plus anchors."""

from tabletop_games.connect_four import ConnectFour
from tabletop_rl.arena import Arena, Eval, SnapshotPool
from tabletop_rl.learners import PPO
from tabletop_rl.models import CNN, ActorCritic
from tabletop_rl.players import MCTS, Random

ppo = PPO(model=ActorCritic(encoder=CNN(channels=64, res_blocks=4)),
          lr=3e-4, num_envs=64, rollout_steps=64, epochs=4)

arena = Arena(
    ConnectFour, ppo,
    name="ppo_connect4", seed=0, max_steps=3_000_000,
    opponents=SnapshotPool(anchors=[Random(), MCTS(simulations=50)], snapshot_every=250_000, max_snapshots=8,
                           self_play_ratio=0.6, historical_ratio=0.3, anchor_ratio=0.1),
    eval=Eval(every=250_000, deals=40, against=[Random(), MCTS(simulations=100)]),
    ckpt_every=100_000,
)

if __name__ == "__main__":
    arena.main()
