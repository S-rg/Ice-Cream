import os

# The tests use the small games in toy_games.py ("toy_games:KuhnPoker"); subprocesses they start (the fake
# Kaggle job) must be able to import it too.
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (HERE, os.environ.get("PYTHONPATH")) if p)
