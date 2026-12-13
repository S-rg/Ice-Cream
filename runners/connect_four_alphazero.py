"""AlphaZero on Connect Four with Gumbel root search (fewer simulations per move)."""

from tabletop_games.connect_four import ConnectFour
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import AlphaZero
from tabletop_rl.models import CNN, ActorCritic, Critic, ValueVector
from tabletop_rl.players import MCTS

net = ActorCritic(encoder=CNN(channels=64, res_blocks=5), critic=Critic(heads=[ValueVector()]))

arena = Arena(
    ConnectFour,
    AlphaZero(model=net, simulations=32, selection="gumbel", num_envs=64, temperature_moves=8),
    name="alphazero_connect4", seed=0, max_steps=1_000_000,
    eval=Eval(every=100_000, deals=20, against=[MCTS(simulations=400)]),
)

if __name__ == "__main__":
    arena.main()
