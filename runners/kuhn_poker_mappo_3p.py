"""MAPPO on three-player Kuhn poker: a shared actor and a centralised critic on the full state, trained against
a pool of its past selves plus a random anchor. Pure self-play is unstable here (some seeds end up worse than
random: in self-play nobody bluffs); with the pool every seed tried beats two random players by about 0.1 chips
a hand after 200k decisions."""

from functools import partial

from tabletop_games.kuhn_poker import KuhnPoker
from tabletop_rl.arena import Arena, Eval, SnapshotPool
from tabletop_rl.learners import MAPPO
from tabletop_rl.models import MLP
from tabletop_rl.players import Random

arena = Arena(
    partial(KuhnPoker, num_players=3),
    MAPPO(model=MLP(hidden=[64, 64]), num_envs=32, rollout_steps=16, lr=1e-3),
    name="mappo_kuhn3p", seed=0, max_steps=200_000,
    opponents=SnapshotPool(anchors=[Random()], snapshot_every=10_000, max_snapshots=20),
    eval=Eval(every=100_000, deals=500, against=[Random()]),
)

if __name__ == "__main__":
    arena.main()
