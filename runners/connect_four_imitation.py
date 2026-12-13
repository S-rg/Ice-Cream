"""Behavioural cloning of an MCTS teacher on Connect Four. Warm-start another learner from the result with
``init_from="runs/imitation_connect4/final.pt"``."""

from tabletop_games.connect_four import ConnectFour
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import Imitation
from tabletop_rl.models import CNN, ActorCritic
from tabletop_rl.players import MCTS, Random

arena = Arena(
    ConnectFour,
    Imitation(model=ActorCritic(encoder=CNN(channels=64, res_blocks=4)), teacher=MCTS(simulations=200),
              num_envs=16),
    name="imitation_connect4", seed=0, max_steps=200_000,
    eval=Eval(every=50_000, deals=20, against=[Random()]),
)

if __name__ == "__main__":
    arena.main()
