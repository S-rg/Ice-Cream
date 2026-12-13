"""Outcome-sampling Monte Carlo CFR on Leduc poker."""

from tabletop_games.leduc_poker import LeducPoker
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import OSMCCFR
from tabletop_rl.players import Random

arena = Arena(
    LeducPoker, OSMCCFR(exploration=0.6),
    name="mccfr_leduc", max_steps=5_000_000,
    eval=Eval(every=500_000, deals=100, against=[Random()], exploitability=True),
)

if __name__ == "__main__":
    arena.main()
