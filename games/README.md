# tabletop-games

Game environments for [tabletop-rl](../tabletop_rl). Each folder is one game:

| folder | game | players | kind |
|---|---|---|---|
| `tictactoe/` | Tic-tac-toe | 2 | perfect information, board (`Box` planes) |
| `connect_four/` | Connect Four, 6x7 | 2 | perfect information, board (`Box` planes) |
| `kuhn_poker/` | Kuhn poker | 2 or more | hidden information, chance; known equilibrium |
| `leduc_poker/` | Leduc poker | 2 | hidden information, chance, two betting rounds |
| `piles/` | Multi-pile Nim with random deals | 2 or more | perfect information; `Entities` observation for set encoders and pointer heads |
| `remember/` | Repeat a bit shown several moves earlier | 1 | tests recurrent memory |
| `openspiel_env/` | Any sequential OpenSpiel game: `game: openspiel:<name>` | any | adapter; needs `open_spiel` |
| `pettingzoo_env/` | A turn-based PettingZoo AEC environment (`PettingZooGame(env_fn)`) | any | adapter; needs `pettingzoo` |

Each game's `configs/` folder holds example training configs, named by game and file:
`tabletop-rl train connect_four/ppo.yaml`, `tabletop-rl kaggle submit connect_four/kaggle_alphazero.yaml`.

```bash
pip install -e tabletop_rl -e games        # from the repository root
tabletop-rl games                          # lists them
tabletop-rl train connect_four/ppo.yaml
```

Installing registers every game with tabletop-rl by name, so a config can say `game: connect_four` or
`game: {id: kuhn_poker, num_players: 3}`; extra keys are passed to the game's constructor.

## Adding a game

1. Make a folder `my_game/` with `game.py` (a class implementing `tabletop_rl.core.game.Game`) and an
   `__init__.py` that imports it.
2. In `pyproject.toml`, add `"tabletop_games.my_game"` to `packages` and a line `my_game =
   "tabletop_games.my_game:MyGame"` under the entry points.
3. Optionally add `my_game/configs/*.yaml`.
4. Reinstall (`pip install -e games`) so the new entry point is registered. Then check the game with
   `tabletop_rl.core.checks.check_game(MyGame)`, which plays random games and asserts the protocol holds.

See the tabletop-rl README for the protocol and its optional capabilities (`clone`, `determinize`, chance nodes,
`infostate_key`, ...).

Tests: `pytest` in this folder (fast), `pytest -m slow` for the learning targets (minutes each).
