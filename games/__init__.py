"""Game environments for tabletop-rl, one subpackage per game.

Training configs live outside this package, in runner scripts. Each game is used directly::

    from tabletop_games.connect_four import ConnectFour
    Arena(ConnectFour, PPO(lr=3e-4)).run("runs/c4")

Installing also registers every game with tabletop-rl by name (``--game connect_four`` on the command line).
"""
