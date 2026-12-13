"""Deep CFR on Leduc poker: advantage networks and a strategy network."""

from tabletop_games.leduc_poker import LeducPoker
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import DeepCFR
from tabletop_rl.models import MLP
from tabletop_rl.players import Random

deep_cfr = DeepCFR(model=MLP(hidden=[128, 128]), num_traversals=100, learning_rate=1e-3,
                   batch_size_advantage=512, batch_size_strategy=512)

arena = Arena(
    LeducPoker, deep_cfr,
    name="deep_cfr_leduc", max_steps=3_000_000,
    eval=Eval(every=300_000, deals=100, against=[Random()], exploitability=True),
)

if __name__ == "__main__":
    arena.main()
