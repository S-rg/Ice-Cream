"""AlphaZero on tic-tac-toe: an actor-critic trained on MCTS visit counts and game outcomes."""

from tabletop_games.tictactoe import TicTacToe
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import AlphaZero
from tabletop_rl.models import CNN, ActorCritic, Critic, ValueVector
from tabletop_rl.players import MCTS, Random

net = ActorCritic(encoder=CNN(channels=32, res_blocks=2), critic=Critic(heads=[ValueVector()]))

arena = Arena(
    TicTacToe, AlphaZero(model=net, simulations=32, num_envs=32, temperature_moves=4),
    name="alphazero_tictactoe", seed=0, max_steps=40_000,
    eval=Eval(every=10_000, deals=25, against=[Random(), MCTS(simulations=200)]),
)

if __name__ == "__main__":
    arena.main()
