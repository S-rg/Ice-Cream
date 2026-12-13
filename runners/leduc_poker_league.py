"""A population league on Leduc poker: three learners of different algorithms train against each other, their
past snapshots and an anchor, rated by Plackett-Luce as they go.

    python runners/leduc_poker_league.py [--parallel]     then: tabletop-rl league-report runs/league_leduc
"""

from tabletop_games.leduc_poker import LeducPoker
from tabletop_rl.arena import League
from tabletop_rl.learners import NFSP, OSMCCFR, PPO
from tabletop_rl.models import MLP
from tabletop_rl.players import Random

learners = {
    "ppo": PPO(model=MLP(hidden=[64, 64]), lr=1e-3, rollout_steps=32),
    "nfsp": NFSP(model=MLP(hidden=[64])),
    "mccfr": OSMCCFR(),
}

league = League(
    LeducPoker, learners,
    anchors=[Random()],                # the first anchor's rating is pinned at 25
    name="league_leduc", seed=0,
    budget_per_learner=300_000,        # decisions per learner (engine steps for tree learners)
    num_envs=32,
    steps_per_round=32,
    snapshot_every=20,                 # rounds
    max_snapshots_per_learner=4,
    print_every=20,
)

if __name__ == "__main__":
    league.main()
