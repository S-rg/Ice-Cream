# Runners

Experiments, kept apart from the games and the library. Each file imports a game class from `tabletop_games`,
builds a learner (with its model) and the arena or league from `tabletop_rl`, and sets every hyperparameter on
the object it belongs to.

```bash
python runners/tictactoe_ppo.py                       # runs/ppo_tictactoe
python runners/tictactoe_ppo.py --steps 50000 --out runs/quick
python runners/tictactoe_ppo.py --resume              # continue after Ctrl-C
python runners/leduc_poker_league.py --parallel
tabletop-rl kaggle submit runners/connect_four_kaggle_ppo.py   # train on Kaggle GPUs
pytest runners                                        # every runner builds
```

To start a new experiment, copy the closest runner and change the objects.
