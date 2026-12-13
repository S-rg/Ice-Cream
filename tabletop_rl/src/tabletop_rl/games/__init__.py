"""Reference games bundled with the library, for tests, examples and benchmarks."""

from tabletop_rl.games.kuhn_poker import KuhnPoker
from tabletop_rl.games.leduc_poker import LeducPoker
from tabletop_rl.games.tictactoe import ConnectFour, TicTacToe

__all__ = ["TicTacToe", "ConnectFour", "KuhnPoker", "LeducPoker"]
