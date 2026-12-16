"""A Connect Four league: AlphaZero and eight model-free learners train against each other, their past
snapshots and three fixed anchors, rated by Plackett-Luce as they go.

    python runners/c4_arena.py [--out DIR] [--resume] [--rounds N]     locally
    tabletop-rl kaggle submit runners/c4_arena.py --hours 6            on Kaggle GPUs
    tabletop-rl kaggle watch c4_arena                                   keep it going until every budget is used
    tabletop-rl league-report runs/c4_arena                             HTML page of a run
"""

from tabletop_games.connect_four import ConnectFour
from tabletop_rl.arena import League
from tabletop_rl.learners import A2C, DQN, NFSP, PPO, QPG, RM, RPG, AlphaZero, NeuRD
from tabletop_rl.models import CNN, ActorCritic, Critic, Q, ValueVector
from tabletop_rl.players import MCTS, Minimax, Random

# AlphaZero gets the big residual CNN; the model-free learners a smaller one, so nine networks fit two T4s.
BIG = CNN(channels=128, res_blocks=8)
SMALL = CNN(channels=64, res_blocks=4)

policy_value = ActorCritic(encoder=SMALL)                          # actor + value head
q_net = ActorCritic(encoder=SMALL, critic=Critic(heads=[Q()]))     # DQN / NFSP read action values

learners = {
    "alphazero": AlphaZero(model=ActorCritic(encoder=BIG, critic=Critic(heads=[ValueVector()])),
                           simulations=32, selection="gumbel"),
    # Model-free learners on library defaults; only the network is set.
    "ppo": PPO(model=policy_value),
    "a2c": A2C(model=policy_value),
    "dqn": DQN(model=q_net),
    "nfsp": NFSP(model=q_net),
    "qpg": QPG(model=policy_value),
    "rpg": RPG(model=policy_value),
    "rm": RM(model=policy_value),
    "neurd": NeuRD(model=policy_value),
}

league = League(
    ConnectFour, learners,
    anchors=[Random(), Minimax(depth=4), MCTS(simulations=100)],   # Random's rating is pinned at 25
    name="c4_arena", seed=426969,
    budget_per_learner=1_000_000,      # decisions each learner makes
    num_envs=64,                       # games side by side at the tables
    steps_per_round=32,                # steps between learner updates
    snapshot_every=50,                 # rounds
    max_snapshots_per_learner=4,
    anchor_seat_prob=0.15,
    snapshot_seat_prob=0.25,
    checkpoint_every=25,               # rounds; Kaggle sessions can end without warning
    parallel=True,                     # each learner in its own process, spread over the GPUs
)

if __name__ == "__main__":
    league.main()
