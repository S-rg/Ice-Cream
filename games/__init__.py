"""Game environments for tabletop-rl, one subpackage per game.

Installing this package registers every game with tabletop-rl by name (entry points in pyproject.toml), so
configs can say ``game: connect_four``. Each game can also be used directly::

    from tabletop_games.connect_four import ConnectFour
"""
