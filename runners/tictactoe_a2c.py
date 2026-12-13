"""A2C on tic-tac-toe against a pool of its past selves plus a random anchor, with A2C's defaults (16 envs x
8 steps, RMSprop lr 7e-4, entropy 0.05). About 0.94 win rate (draws count half) against random after 600k
steps, about a minute on a laptop CPU."""

from tabletop_games.tictactoe import TicTacToe
from tabletop_rl.arena import Arena, Eval, SnapshotPool
from tabletop_rl.learners import A2C
from tabletop_rl.models import MLP
from tabletop_rl.players import Minimax, Random

arena = Arena(
    TicTacToe, A2C(model=MLP(hidden=[128, 128])),
    name="a2c_tictactoe", seed=0, max_steps=600_000,
    opponents=SnapshotPool(anchors=[Random()], snapshot_every=10_000, max_snapshots=20),
    eval=Eval(every=200_000, deals=100, against=[Random(), Minimax()]),
)

if __name__ == "__main__":
    arena.main()
