"""AlphaZero on Connect Four sized for a Kaggle GPU notebook (4 vCPUs, 1-2 x T4 or a P100).

Three self-play worker processes run the tree search (Python, CPU bound) and evaluate leaves on the GPU (both
GPUs when there are two); the main process trains in fp16. Check the throughput first with `tabletop-rl bench`,
and raise num_envs while the GPU is not busy. To run it on Kaggle:

    tabletop-rl kaggle submit runners/connect_four_kaggle_alphazero.py
"""

from tabletop_games.connect_four import ConnectFour
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import AlphaZero
from tabletop_rl.models import CNN, ActorCritic, Critic, ValueVector
from tabletop_rl.players import MCTS, Minimax

net = ActorCritic(encoder=CNN(channels=128, res_blocks=8), critic=Critic(heads=[ValueVector()]))

alphazero = AlphaZero(
    model=net,
    num_workers=3,        # one per spare vCPU; the main process trains
    num_envs=128,         # per worker: games searched together (leaf batch size)
    rollout_steps=8,
    simulations=64,
    selection="gumbel",
    temperature_moves=8,
    batch_size=1024,
    updates_per_step=8,
    replay_size=500_000,
    min_replay=20_000,
    lr=2e-3,
)

arena = Arena(
    ConnectFour, alphazero,
    name="alphazero_connect4_kaggle", seed=0, max_steps=5_000_000,
    eval=Eval(every=250_000, deals=20, against=[MCTS(simulations=400), Minimax(depth=4)]),
    ckpt_every=100_000,   # Kaggle sessions end without warning: resume with --resume
)

if __name__ == "__main__":
    arena.main()
