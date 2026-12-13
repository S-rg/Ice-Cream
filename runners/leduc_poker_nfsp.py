"""Neural Fictitious Self-Play on Leduc poker (the average policy is the playable one)."""

from tabletop_games.leduc_poker import LeducPoker
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import NFSP
from tabletop_rl.models import MLP
from tabletop_rl.players import Random

nfsp = NFSP(model=MLP(hidden=[128]), num_envs=16, rl_learning_rate=0.01, sl_learning_rate=0.01,
            q_replay_memory_size=200_000, reservoir_buffer_capacity=2_000_000, q_update_target_every=300)

arena = Arena(
    LeducPoker, nfsp,
    name="nfsp_leduc", seed=0, max_steps=3_000_000,
    eval=Eval(every=300_000, deals=100, against=[Random()], exploitability=True),
)

if __name__ == "__main__":
    arena.main()
