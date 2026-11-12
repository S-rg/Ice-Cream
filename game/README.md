# Ice Cream (Game Engine)

Pure Python and NumPy rules engine, state machine, and observation contract for the Ice Cream card game.
Zero machine learning dependencies.

## Explicit chance and OpenSpiel

`Game(rules, explicit_chance=True)` makes every card that leaves the deck a chance node: each card of the initial
deal, the card drawn at the start of a turn, and a penalty card. At a chance node `game.is_chance_node` is true,
`game.chance_outcomes()` lists `(rank, probability)` over the ranks left in the draw pile, and
`game.apply_chance(rank)` deals one; `step` refuses to run until it has. The draw pile is a multiset in this mode,
so reshuffling the discard pile needs no randomness. The default mode is unchanged.

With the optional extra (`pip install -e ".[openspiel]"`), `icecream.adapters.openspiel` provides:

- `load_game(rules)`: the game as an OpenSpiel Python game (`python_icecream`, also loadable with
  `pyspiel.load_game` after `register()`): explicit chance, zero-sum terminal utilities
  `(mean of the other seats' scores - own score) / 10`, perfect-recall information-state strings (or
  `information="observation"` for the current observation only).
- `compile_game(rules)`: the whole tree enumerated once and loaded as an OpenSpiel C++ `efg_game`, so OpenSpiel's
  C++ CFR, best response and NashConv run at C++ speed, with a map from its information states back to `InfoSet`s
  and actions. Only tiny variants fit (1 slot and 1 turn: about 16k nodes; 1 slot and 2 turns: about 190k).
