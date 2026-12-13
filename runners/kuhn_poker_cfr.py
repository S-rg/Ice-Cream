"""CFR+ on Kuhn poker: converges to the Nash equilibrium (game value -1/18) in seconds."""

from tabletop_games.kuhn_poker import KuhnPoker
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import CFRPlus
from tabletop_rl.players import Random

arena = Arena(
    KuhnPoker, CFRPlus(),
    name="cfr_kuhn", max_steps=60_000,  # engine steps; one iteration is about 114
    eval=Eval(every=10_000, deals=200, against=[Random()], exploitability=True),
)

if __name__ == "__main__":
    arena.main()
