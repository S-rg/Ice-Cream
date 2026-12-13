"""PPO on tic-tac-toe against a pool of its past selves plus a random anchor.

Pure self-play tends to settle into drawing against itself and forgets how to punish weak play; the pool
prevents that. About 0.93 win rate (draws count half) against random after 300k steps, a few minutes on a
laptop CPU; 600k steps also draws perfect play (minimax) most of the time.

    python runners/tictactoe_ppo.py [--out DIR] [--resume] [--steps N]
"""

from tabletop_games.tictactoe import TicTacToe
from tabletop_rl.arena import Arena, Eval, SnapshotPool
from tabletop_rl.learners import PPO
from tabletop_rl.models import MLP
from tabletop_rl.players import Minimax, Random

ppo = PPO(model=MLP(hidden=[128, 128]), lr=1e-3, num_envs=32, rollout_steps=32)

arena = Arena(
    TicTacToe, ppo,
    name="ppo_tictactoe", seed=0, max_steps=300_000,
    opponents=SnapshotPool(anchors=[Random()], snapshot_every=10_000, max_snapshots=20,
                           self_play_ratio=0.5, historical_ratio=0.3, anchor_ratio=0.2),
    eval=Eval(every=100_000, deals=100, against=[Random(), Minimax()]),
    ckpt_every=100_000,
)

if __name__ == "__main__":
    arena.main()
