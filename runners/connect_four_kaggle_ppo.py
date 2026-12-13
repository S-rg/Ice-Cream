"""PPO with a residual CNN on Connect Four, sized for a Kaggle GPU notebook.

Large rollouts keep the GPU busy: 512 games x 32 steps = 16k decisions per update, trained in fp16 minibatches
of 2k. One network call per step covers both seats. To run it on Kaggle:

    tabletop-rl kaggle submit runners/connect_four_kaggle_ppo.py
"""

from tabletop_games.connect_four import ConnectFour
from tabletop_rl.arena import Arena, Eval, SnapshotPool
from tabletop_rl.learners import PPO
from tabletop_rl.models import CNN, ActorCritic
from tabletop_rl.players import MCTS, Minimax, Random

ppo = PPO(model=ActorCritic(encoder=CNN(channels=128, res_blocks=6)),
          lr=3e-4, num_envs=512, rollout_steps=32, epochs=4, num_minibatches=8)

arena = Arena(
    ConnectFour, ppo,
    name="ppo_connect4_kaggle", seed=0, max_steps=50_000_000,
    opponents=SnapshotPool(anchors=[Random(), Minimax(depth=2)], snapshot_every=1_000_000, max_snapshots=10),
    eval=Eval(every=1_000_000, deals=40, against=[Random(), Minimax(depth=4), MCTS(simulations=200)]),
    ckpt_every=500_000,
)

if __name__ == "__main__":
    arena.main()
