"""Discounted CFR on Leduc poker, with exact exploitability as it trains."""

from tabletop_games.leduc_poker import LeducPoker
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import DCFR
from tabletop_rl.players import Random

arena = Arena(
    LeducPoker, DCFR(),
    name="dcfr_leduc", max_steps=2_000_000,
    eval=Eval(every=200_000, deals=100, against=[Random()], exploitability=True),
)

if __name__ == "__main__":
    arena.main()
