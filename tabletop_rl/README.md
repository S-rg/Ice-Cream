# tabletop-rl

Reinforcement learning, search and leagues for turn-based games: two or more players, perfect or hidden
information, with or without chance. You write one small `Game` class; every algorithm, search agent, league and
evaluation tool then works on it, and every part of a learner (encoder, memory, actor head, critic head, search,
opponents) is chosen in config.

The library holds the algorithms, search, leagues, evaluation and runners, and no games. Games come from game
packages, such as `tabletop-games` (tic-tac-toe, Connect Four, Kuhn and Leduc poker, OpenSpiel and PettingZoo
adapters, with example configs). The examples below use it.

```bash
pip install ./tabletop_rl                # numpy, torch, pyyaml, tqdm
pip install ./games                      # a game package (tabletop-games)
pip install "./tabletop_rl[openspiel]"   # optional: the OpenSpiel CFR solvers
```

## Quick start

```bash
tabletop-rl train tictactoe/ppo.yaml --out runs/ttt          # a config shipped by the game package
tabletop-rl eval --agents ckpt:runs/ttt/final.pt minimax --deals 100
tabletop-rl train tictactoe/alphazero.yaml --out runs/az
tabletop-rl eval --agents '{name: mcts, simulations: 64, net: "ckpt:runs/az/final.pt"}' random
tabletop-rl train kuhn_poker/cfr.yaml --out runs/cfr
tabletop-rl exploitability --agents ckpt:runs/cfr/final.pt random
```

Ctrl-C stops a run cleanly after writing a checkpoint, and `--resume` continues it. `tabletop-rl inspect` shows what
a checkpoint holds; `tabletop-rl games | algos | agents` list what is registered.

From Python:

```python
from tabletop_rl.algos import build_trainer
from tabletop_rl.arena import evaluate
from tabletop_rl.core.registry import game_factory

make_game = game_factory("connect_four")
trainer = build_trainer({"name": "ppo", "lr": 5e-4, "num_envs": 32}, make_game, seed=0,
                        model={"encoder": {"type": "cnn", "channels": 32, "res_blocks": 2}})
while trainer.total_steps < 200_000:
    trainer.train_step()
trainer.save_checkpoint("c4.pt")
print(evaluate(make_game, [trainer.eval_agents()[0], "random"], deals=100))
```

## Training on a GPU (Kaggle)

Trainers use the GPU whenever torch can see one (`--device auto`, the default; `cpu`, `cuda`, `cuda:1` also work).
On CUDA they train and act in fp16 with loss scaling (`amp: auto` in an `algo:` block; `amp: false` turns it off).
Checkpoints load on any device.

### From your terminal, over one or more Kaggle accounts

`tabletop-rl kaggle` drives Kaggle through the official `kaggle` CLI (`pip install "tabletop-rl[kaggle]"`). One-time setup per
account: verify the phone number on Kaggle (GPUs need it), create a token under Settings -> API, then store it:

```bash
tabletop-rl kaggle add-account <kaggle-username>     # asks for the token; saved with mode 600
tabletop-rl kaggle accounts                          # weekly GPU hours left on each account
```

Tokens live in `~/.config/tabletop-rl/kaggle-accounts/<username>/` (or `$TABLETOP_RL_KAGGLE_ACCOUNTS`), never in
the repository. Then:

```bash
tabletop-rl kaggle bench --quick                                  # GPU checks and throughput (bench.txt)
tabletop-rl kaggle submit connect_four/kaggle_alphazero.yaml         # start a run
tabletop-rl kaggle status                                         # all runs
tabletop-rl kaggle watch alphazero-connect4-kaggle                # keep it going until max_steps
```

- **Choosing the account.** Each session goes to the account with the most GPU time left that is not already
  running one of your runs (`--account` picks one). The session runs for 11.5 hours, or less if the account has
  less time left. `watch` checks every 15 minutes. When a session ends, it downloads the outputs and starts the
  next session, on whichever account has time then. If no account has time, it sleeps until the earliest weekly
  refresh.
- **What gets uploaded.** All uploads are private to the account.
  - The code goes up as wheels (tabletop-rl and your game packages) in the dataset `<user>/tabletop-rl-wheel`, only when
    the code has changed.
  - Each session is a script kernel `<user>/tabletop-rl-<run>` with a T4 x2 GPU and Internet off.
  - When a run continues, the last session's run directory goes up as `<user>/tabletop-rl-run-<run>`. That is
    how a run moves between accounts.
- **Local copies.** `runs/kaggle/<run>/` holds the session history (`job.json`) and the last session's outputs
  (`output/<run>/`, with its checkpoints, `metrics.csv` and log). `tabletop-rl kaggle fetch <run>` downloads them
  at any time.
- Kernels have no Internet. The runner ships wheels of tabletop-rl and of every package installed from source
  that provides games through the `tabletop_rl.games` entry points. A game or agent in any
  other module (`my_pkg.mod:MyGame`) is not uploaded, so put it in a game package.

### In a notebook

```bash
!pip install -q --no-deps /kaggle/input/<dataset>/*.whl     # tabletop_rl and game package wheels
!tabletop-rl bench --quick
!tabletop-rl train connect_four/kaggle_alphazero.yaml --out /kaggle/working/az --max-hours 11.5
```

Configs shipped by a game package are named `<game>/<file>` (`connect_four/kaggle_ppo.yaml`). Write runs to `/kaggle/working` so they
survive the session, and continue them with `--resume`. Use the `tabletop-rl` command rather than Python cells.
AlphaZero's self-play workers are separate processes and cannot import classes defined in a notebook.

What makes it fast:

- **Big batches.** A learner makes one network call per step for every seat it plays, so batch size is
  `num_envs` (PPO) or the number of games being searched (AlphaZero). Raise `num_envs` until `bench` stops
  improving.
- **Self-play workers for search.** MCTS runs in Python on one CPU core, however fast the GPU is.
  `num_workers: 3` in an AlphaZero `algo:` block runs self-play in three processes, using Kaggle's 4 vCPUs. Each
  worker evaluates its leaves on the GPU, spread over both GPUs on a 2 x T4 machine. The main process trains.
  Workers play self-play only.
- **Two GPUs in a league.** `tabletop-rl league ... --parallel` runs each learner in its own process, and puts them
  on alternate GPUs.
- Single-decision agents (evaluation opponents, `ckpt:` agents) run on CPU, where a batch of one is faster.

## Three ways to learn

1. **Actor-critic in self-play.** `ppo`, `a2c`, `mappo` (centralised critic over `state_observation`), recurrent or
   not. Every seat is played by the learner.
2. **Against other agents.** An `opponents:` block seats fixed agents, past snapshots of the learner, or both:
   ```yaml
   opponents: {type: league, agents: [random, "mcts:simulations=50"], snapshot_every: 20000,
               self_play_ratio: 0.5, historical_ratio: 0.3, anchor_ratio: 0.2}
   ```
   It works with every algorithm that learns by playing. For several learners trained against each other and
   rated as they go, use the **population league** (`tabletop-rl league leduc_poker/league.yaml`). Its learners
   may be any mix of algorithms, the CFR family included. Learners can run in separate processes with `--parallel`,
   and `tabletop-rl league-report` turns a run into an HTML page.
3. **AlphaZero-style.** `alphazero` trains an actor-critic on MCTS visit counts and game outcomes, with PUCT or
   Gumbel root selection, chance nodes, and n-player value vectors. At play time, the `mcts` agent puts tree
   search on top of **any** trained actor-critic checkpoint (PPO, MAPPO, AlphaZero, ...):
   `{name: mcts, simulations: 200, net: "ckpt:run/final.pt"}`. For hidden-information games it searches by
   determinization (IS-MCTS or PIMC).

All registered algorithms:

| family | algorithms |
|---|---|
| actor-critic | `ppo`, `a2c`, `mappo` |
| search | `alphazero`, `imitation` (distil any teacher agent, e.g. MCTS) |
| value-based | `dqn`, `boltzmann_dqn`, `dmc`, `nfsp`, `tabular_q` |
| policy gradient | `qpg`, `rpg`, `rm`, `neurd` |
| regret minimisation | `cfr`, `cfr_plus`, `dcfr`, `os_mccfr`, `es_mccfr`, `deep_cfr`, `escher`, `spiel_cfr*` (OpenSpiel) |

## Swappable networks

```yaml
model:
  encoder: {type: cnn, channels: 64, res_blocks: 4}   # mlp | cnn | deepsets | set_transformer | gnn | dict | auto
  memory:  {type: gru}                                # none | gru | lstm
  actor:   {head: {type: categorical}}                # categorical | pointer | factored
  critic:
    encoder: shared                                   # or a separate encoder config
    heads: [{type: value_vector}]                     # value | value_vector | q, optionally privileged: true
```

`actor` may also set its own `encoder` / `memory`. `encoder: auto` picks a suitable encoder for each part of the
observation space. The pointer head scores the entities of an `Entities` observation, so actions that refer to
"this card" or "this piece" are scored from that object's embedding. Your own parts plug in by name:

```python
from tabletop_rl.nn import Encoder, register_encoder

@register_encoder("my_board")
class MyBoard(Encoder): ...
```

## Adding your own game

Subclass `tabletop_rl.core.Game`, then use it as `game: {id: "my_pkg.my_module:MyGame", any_kwarg: 1}` in any
config, or register it with `register_game("my_game", MyGame)`.

```python
from tabletop_rl.core.game import TERMINAL, Game, GameSpec
from tabletop_rl.core.spaces import Box

class MyGame(Game):
    def __init__(self):
        self.spec = GameSpec(name="my_game", num_players=2, num_actions=9, obs_space=Box((27,)))
    def reset(self, seed=None): ...
    def current_player(self): ...        # 0..P-1, CHANCE (-1) or TERMINAL (-2)
    def legal_mask(self): ...            # bool[num_actions]
    def step(self, action): ...
    def is_terminal(self): ...
    def returns(self): ...               # float[P], higher is better
    def observation(self, player): ...   # matches spec.obs_space
```

Observation spaces are `Box`, `Discrete`, `Dict` and `Entities` (a variable-size set of objects with a mask, and
optionally an action map for the pointer head).

Some features need optional methods. Algorithms check for them when they are built and say what is missing:

| method | needed by |
|---|---|
| `clone()` | MCTS, AlphaZero, minimax, CFR family, exploitability |
| `chance_outcomes()` / `apply_chance()` | exact chance in CFR, expectimax, exploitability |
| `determinize(player, rng)` | MCTS on hidden-information games |
| `state_observation()` | MAPPO / privileged critics, ESCHER |
| `infostate_key(player)` | tabular CFR / MCCFR / Q-learning, exploitability |
| `observation_text(player)` | the LLM agent |
| `potential(player)` | potential-based reward shaping |
| `aux_targets(player)` | auxiliary losses |

`tabletop_rl.core.checks.check_game(MyGame)` plays random games and asserts the protocol holds. Defining and
checking a game does not import torch.

A game package makes its games available by name through two entry point groups in its `pyproject.toml`:

```toml
[project.entry-points."tabletop_rl.games"]
connect_four = "my_games.connect_four:ConnectFour"   # game: connect_four
openspiel = "my_games.openspiel:OpenSpielGame"       # an adapter: game: openspiel:kuhn_poker -> OpenSpielGame("kuhn_poker")

[project.entry-points."tabletop_rl.configs"]
my_games = "my_games"                                # configs named "connect_four/ppo.yaml" -> my_games/connect_four/configs/ppo.yaml
```

`register_game("name", factory)` does the same at runtime, and `game: my_pkg.module:Factory` needs no
registration. The library's own tests use small private copies of a few games (`tests/toy_games.py`).

## Agents and evaluation

Agent specs are used everywhere an agent is accepted (`eval`, `tournament`, opponents, league anchors):
`random`, `first_legal`, `minimax[:depth=4]`, `mcts:simulations=200[,selection=gumbel|mode=pimc]`,
`ckpt:path.pt[#policy]`, `llm`, `remote`, or `my_pkg.module:factory`.

- `evaluate` replays every deal once per seat rotation.
- `round_robin` runs tournaments with Elo or Plackett–Luce ratings.
- `exploitability` computes exact NashConv for small games.

## Layout

```
core/         Game protocol, spaces, registry, conformance checks
nn/           encoders, memory, heads, ActorCritic, registry
search/       MCTS (PUCT / UCT / Gumbel, chance, IS-MCTS / PIMC)
rollout/      vectorised and per-seat collectors, reward shaping
opponents/    self-play / fixed / snapshot providers, population league, parallel learners, league report
algos/        trainers
agents/       agents and agent specs
arena/        evaluation, tournaments, ratings, exploitability
experiments/  config pipeline, checkpoints, CLI, bench, Kaggle runner
```

Tests: `pytest` (fast suite); `pytest -m slow` for the long learning checks.

Third-party code (RLCard, OpenSpiel) is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
