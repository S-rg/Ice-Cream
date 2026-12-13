"""Double DQN on Connect Four against a fixed pool of opponents."""

from tabletop_games.connect_four import ConnectFour
from tabletop_rl.arena import Arena, Eval, FixedPool
from tabletop_rl.learners import DQN
from tabletop_rl.models import CNN, ActorCritic, Critic, Q
from tabletop_rl.players import MCTS, FirstLegal, Random

net = ActorCritic(encoder=CNN(channels=32, res_blocks=2), critic=Critic(heads=[Q()]))

arena = Arena(
    ConnectFour, DQN(model=net, shared_policy=True, num_envs=16),
    name="dqn_connect4", seed=0, max_steps=1_000_000,
    opponents=FixedPool([Random(), FirstLegal(), MCTS(simulations=20)]),
    eval=Eval(every=100_000, deals=50, against=[Random(), MCTS(simulations=50)]),
)

if __name__ == "__main__":
    arena.main()
