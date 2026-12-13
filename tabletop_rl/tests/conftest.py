import importlib.util

import pytest

if importlib.util.find_spec("tabletop_games") is None:
    pytest.exit("The tests play the games in ../games: pip install -e games (from the repository root)", returncode=4)
