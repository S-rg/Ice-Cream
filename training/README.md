# Ice Cream RL (Training & Evaluation Library)

Reinforcement learning, neural models, agents and evaluation for the Ice Cream card game. This library talks to the
game engine only through the public `icecream` API and `icecream.oracle`.

- [Setup](#setup)
- [Quick start](#quick-start)
- [The command line](#the-command-line)
  - [`train`](#train) · [`eval`](#eval) · [`tournament`](#tournament) · [`sweep`](#sweep) · [`inspect`](#inspect) · [`longrun`](#longrun) · [`league`](#league-population-league)
- [Playing against trained agents](#playing-against-trained-agents)
- [Algorithms](#algorithms)
- [Experiment config reference](#experiment-config-reference)
  - [`league`](#league) · [`init_from`](#init_from)
- [Run directories, resuming and logs](#run-directories-resuming-and-logs)
- [Agent specs](#agent-specs)
- [Benchmark suites](#benchmark-suites)
- [Python API](#python-api)
- [Tests](#tests)
- [Credits](#credits)

## Setup

```bash
cd training
pip install -e ".[dev]"      # also needs the game engine: pip install -e ../game
pip install -e "../game[openspiel]"   # optional: exact CFR solvers and exploitability
```

Every command below runs from the `training/` directory. Config paths are relative to it.

## Quick start

```bash
# Train a 2-player PPO policy (a short run)
python -m icecream_rl.experiments.run train src/icecream_rl/experiments/configs/gru_flat_ppo.yaml

# Play it against the heuristic bot
python -m icecream_rl.experiments.run eval --agents ckpt:runs/gru_flat_ppo/final.pt heuristic

# Train four independent learners in 4-player self-play, overnight
python -m icecream_rl.experiments.run train src/icecream_rl/experiments/configs/mappo_4p_hetero.yaml --max-hours 12

# ...stop it with Ctrl-C at any point, then continue later
python -m icecream_rl.experiments.run train src/icecream_rl/experiments/configs/mappo_4p_hetero.yaml --resume

# Put two of the trained seats at a table with two heuristic bots
python -m icecream_rl.experiments.run eval --suite core4p \
    --agents ckpt:runs/mappo_4p_hetero/ckpt_latest.pt#seat0 \
             ckpt:runs/mappo_4p_hetero/ckpt_latest.pt#seat1 heuristic heuristic

# Play against your trained agents yourself, in the browser
python -m icecream_rl.play --open-browser

# Other algorithms: NFSP, DQN, DMC, CFR, ...
python -m icecream_rl.experiments.run train src/icecream_rl/experiments/configs/nfsp_2p.yaml

# Copy the heuristic bot, then start PPO from that against a league of past selves
python -m icecream_rl.experiments.run train src/icecream_rl/experiments/configs/imitation_heuristic.yaml
python -m icecream_rl.experiments.run train src/icecream_rl/experiments/configs/ppo_league.yaml
```

To warm-start `ppo_league` from the imitation run, uncomment its `init_from:` line.

## The command line

All commands are subcommands of `python -m icecream_rl.experiments.run`.

| command | what it does |
|---|---|
| `train` | Trains from an experiment YAML. It writes checkpoints, logs and periodic evaluations, and can resume. |
| `eval` | Plays one agent per seat, with deals replayed across seat assignments so seat position doesn't skew results. |
| `tournament` | Round-robin over a pool of agents. |
| `sweep` | Random hyperparameter search: trains several short runs and scores each against the heuristic. |
| `inspect` | Shows what a checkpoint holds and the agent spec for each policy in it. |
| `league` | Trains several learners, of different algorithms, against each other at shared tables, and rates them live. |

### `train`

```
python -m icecream_rl.experiments.run train CONFIG [options]
```

Builds the rules, models and trainer described by `CONFIG` (see [the config reference](#experiment-config-reference))
and trains until the step budget, the wall-clock limit or Ctrl-C, whichever comes first. Every run writes to a run
directory (see [Run directories](#run-directories-resuming-and-logs)).

| option | default | meaning |
|---|---|---|
| `CONFIG` | required | Path to the experiment YAML. |
| `--steps N` | `budget.total_steps` | Total environment-step budget. On `--resume` this is still the total, not extra steps. |
| `--out DIR` | `runs/<name>` | Run directory. |
| `--output PATH` | none | Also save the final checkpoint here when the budget is reached. |
| `--resume` | off | Continue from `<run dir>/ckpt_latest.pt`: weights, optimizer state, step count and LR/entropy schedules. If there's no checkpoint, it starts fresh. |
| `--max-hours H` | none | Wall-clock limit. The run checkpoints and stops when it's reached. |
| `--ckpt-every N` | `200000` | Steps between overwrites of `ckpt_latest.pt`. `0` writes only on exit. |
| `--snapshot-every N` | `1000000` | Steps between kept `ckpt_step<N>.pt` snapshots. `0` disables them. |
| `--eval-every N` | `eval.every`, else `500000` | Steps between evaluations. `0` disables them. |
| `--eval-deals N` | `eval.deals`, else `40` | Deals in the policies-vs-each-other evaluation (per-seat runs only). |
| `--anchor-games N` | `eval.anchor_games`, else `40` | Games per matchup against each anchor bot (heuristic, random). |
| `--eval-seed N` | `eval.seed`, else `98765` | Seed for evaluation deals. Keeping it fixed makes evaluations comparable across the run. |
| `--no-past-eval` | off | Skip the evaluation matches against this run's own kept snapshots (see [`eval.csv`](#run-directories-resuming-and-logs)). |
| `--device D` | `algo.device` | Torch device, e.g. `cpu`, `cuda`, `mps`. |
| `--seed N` | top-level `seed` | Seeds Python, NumPy and torch before the models are built. |
| `--log-every N` | `1` | Write a `metrics.csv` / `action_mix.csv` row every N updates. |
| `--print-every N` | `20` | In `log` progress mode, print a progress line every N updates. |
| `--progress MODE` | `auto` | `bar` (tqdm), `log` (plain lines, good for `nohup`/files), `none`, or `auto` (a bar on a terminal, otherwise lines). |

Interrupting: the first Ctrl-C (or SIGTERM) finishes the current update, writes `ckpt_latest.pt` and exits. A second
Ctrl-C exits immediately. A checkpoint is also written if the run crashes.

### `eval`

```
python -m icecream_rl.experiments.run eval --agents SPEC [SPEC ...] [options]
```

Pass exactly one [agent spec](#agent-specs) per seat: two specs for 2-player rules, four for 4-player rules, and so
on.

- **2 players:** every deal is played twice with the seats swapped (duplicate deals), and the pair of games is scored
  together. Prints wins, draws and mean scores.
- **3–4 players:** every deal is replayed once per seat rotation, so each agent sits in every seat on every deal.
  Prints a leaderboard with win rate (ties split), mean score and mean score per seat.

| option | default | meaning |
|---|---|---|
| `--agents` | required | One agent spec per seat. Repeated specs get `_2`, `_3`… suffixes in the output. |
| `--suite NAME` | `core2p` | [Benchmark ruleset](#benchmark-suites) to play under. |
| `--rules-from CONFIG` | none | Use the `rules:` block of an experiment YAML instead of `--suite`. This lets you evaluate a checkpoint under exactly the rules it was trained on. |
| `--games N` | `50` | Deals. 2 players: games played = 2N (N without duplicates). P players: games played = N × P. |
| `--seed N` | `42` | Seed for the deals. |
| `--no-duplicate` | off | 2 players only: play each deal once, without swapping seats. |
| `--temperature T` | `1` for NFSP/CFR checkpoints, else `0` | Sampling temperature for checkpoint agents. `0` always picks the highest-scoring legal action (deterministic); `1` samples from the policy. NFSP and CFR produce mixed strategies, so they sample by default. |

Before any games are played, `eval` checks that each checkpoint agent was trained for this player count. A 4-player
policy has a 78-action space and a 2-player one has 38, so they can't be swapped. Table policies (CFR, tabular Q)
are checked the same way. CFR is usually trained on a small variant, so evaluate it with `--rules-from` its own
config.

In 2-player results, a pair of games where both agents' totals are equal counts as a draw, and the win rate is
`wins / (wins + losses)`. If every pair is a draw, the win rate shows as 50%, which is common with barely trained
greedy policies.

### `tournament`

```
python -m icecream_rl.experiments.run tournament --agents SPEC SPEC [SPEC ...] [options]
```

Takes the same options as `eval` (`--games` defaults to `30`).

- **2 players:** every pair of agents plays a duplicate-deal match. Prints a leaderboard with ratings and the payoff
  matrix (row's win rate against column).
- **3–4 players:** with P seats and a pool of M ≥ P agents, every combination of P agents plays a seat-rotated match
  on the same deals. Prints standings totalled over every table each agent sat at. There are C(M, P) tables, so the
  number grows quickly with the pool size.

### `sweep`

```
python -m icecream_rl.experiments.run sweep SWEEP_CONFIG [options]
```

For each trial, it samples one value per `search_space` key, trains a fresh run in memory (it writes no files), then
scores the trial's first policy against the heuristic. Prints trials ranked by win rate.

| option | default | meaning |
|---|---|---|
| `SWEEP_CONFIG` | required | YAML with `base_config` (a normal experiment config) and `search_space`. |
| `--trials N` | `4` | Number of trials. |
| `--steps N` | `base_config.budget.total_steps`, else `2000` | Steps per trial. |
| `--eval-games N` | `10` | Deals in each trial's match against the heuristic. |
| `--seed N` | random | Seed for sampling the search space. |
| `--device D` | `algo.device` | Torch device. |
| `--progress MODE` | `auto` | As for `train`. |

Unless the config sets them, trials use `num_envs: 8`, `rollout_steps: 16` and `epochs: 2`.

```yaml
name: sweep_flat_ppo
base_config:            # any experiment config
  rules: {num_players: 2, max_slots: 4}
  model: {name: flat_mlp, hidden_dim: 128}
  algo: {name: ppo, lr: 0.0003}
  budget: {total_steps: 2000}
search_space:           # dotted path into base_config -> list of choices
  algo.lr: [0.0001, 0.0003, 0.001]
  model.hidden_dim: [64, 128, 256]
```

### `inspect`

```
python -m icecream_rl.experiments.run inspect CHECKPOINT
```

Prints the algorithm, step count, rules hash, hyperparameters and each policy's model config, along with the exact
`ckpt:` spec that loads each policy.

### `exploitability`

```
python -m icecream_rl.experiments.run exploitability --agents SPEC [SPEC ...] [--rules-from CONFIG]
```

Exact NashConv of each agent: how much the seats could gain together by best-responding to it (0 at a Nash
equilibrium), in reward units (score difference / 10); exploitability is NashConv / players. It enumerates every
deal, so it needs `open_spiel` and a tiny rule variant: the default is one card each, one turn, matching on (about
16k tree nodes, under a second per agent); one card and two turns (about 190k nodes) takes several seconds.

```
Exact NashConv on rules a9826be7 (score difference / 10; 0 = Nash):
  heuristic                        nash_conv 0.015107   exploitability 0.007554
  random                           nash_conv 0.215784   exploitability 0.107892
```

Best responses have perfect recall, so this is the agent's true exploitability. Agents are asked for their action
probabilities at one representative observation per information state: exact for CFR tables, feed-forward networks
and rule-based bots; an approximation for recurrent networks (memory reset at each query). Black-box stochastic
agents are sampled `--samples` times (default 64), so their figure carries sampling noise.
From Python: `icecream_rl.arena.exploitability.nash_conv(agent, rules)`.

### `longrun`

`python -m icecream_rl.experiments.longrun CONFIG [options]` is an alias for `train` with identical options. It's kept
so existing commands and scripts keep working.

### `league` (population league)

```
python -m icecream_rl.experiments.run league CONFIG [options]
```

A population league: several learners (each its own algorithm and model) train by playing each other, frozen
snapshots of themselves and anchor bots at shared tables, and everyone is rated after every game. See
`configs/league_4p.yaml`.

Each round, `num_envs` games run side by side for `steps_per_round` steps, then every learner updates with its own
algorithm from its own decisions. Every game that starts gets a lineup of distinct members: each seat is an anchor
with probability `anchor_seat_prob`, a snapshot with `snapshot_seat_prob` (once any exist) and a learner otherwise,
with at least one learner per table. Learners behind on their decision budget are seated more often, so all of them
get the same amount of experience. Every `snapshot_every` rounds each learner leaves a frozen copy that keeps
being rated (at most `max_snapshots_per_learner` each; older ones are removed).

Ratings use the Weng–Lin Plackett–Luce model (as in `openskill`), which rates a whole finishing order at once. The
leaderboard ranks by `mu − 3·sigma`. The `fixed_anchor` (the heuristic) stays at 25, so above 25 means stronger
than the heuristic, and ratings are comparable across rounds and runs. Learning still uses each algorithm's usual
reward; the rating is the scoreboard. Learners play with exploration on, so their live rating slightly understates
them; their snapshots play greedily (NFSP samples its average policy).

Supported learner algorithms: `ppo`, `a2c`, `mappo`, `dqn`, `nfsp`, `dmc`, `tabular_q`, `qpg`, `rpg`, `rm`,
`neurd`, `boltzmann_dqn`, the tree-search learners `os_mccfr`, `es_mccfr`, `deep_cfr` and `escher`, and the exact
solvers `cfr_full`, `cfr_plus` and `dcfr` on tiny variants (not yet
`cfr` or `imitation`). Tree-search learners play and are rated at the tables but train on their own simulations
between rounds, with the same engine-step budget; `configs/league_tiny2p.yaml` pits them against learners that learn
from play on a small variant. `configs/league_rlcard_vs_openspiel.yaml` puts the
RLCard-derived and OpenSpiel-derived algorithms (and PPO) at the same tables with equal network sizes. Each learner plays as one shared policy whichever seat it is in (`shared_policy` is forced to true).
PPO, A2C and MAPPO work with every model, recurrent and token models included: each learner keeps a separate memory
per game and seat, and its critic gets the privileged state as in self-play. In a league they learn from every seat
they hold, the shaping reward is measured between a seat's own consecutive decisions, and every seat that played a
game gets its final result.

Every entry in `learners:` is built on its own, with its own networks, optimizer, replay memory and rating, so the
same algorithm can join several times with different hyperparameters or models (say a small fast DQN and a large
slow one) and they compete as separate members. Ids must be unique; without an `id`, a learner is named after its
algorithm (`dqn`, `dqn_2`, ...).

| option | default | meaning |
|---|---|---|
| `CONFIG` | required | League YAML: `rules`, `league` and a `learners` list of `{id, algo, model}`. |
| `--out DIR` | `runs/<name>` | Run directory. |
| `--resume` | off | Continue from `<run dir>/state.json`: learners, budgets, ratings and snapshots. |
| `--rounds N` | none | Stop after N more rounds. |
| `--max-hours H` | none | Wall-clock limit. |
| `--budget-per-learner N` | `league.budget_per_learner` | Decisions per learner before the league ends. |
| `--print-every N` | `league.print_every` (10) | Rounds between leaderboard printouts. |
| `--checkpoint-every N` | `league.checkpoint_every` (25) | Rounds between checkpoints (one is always written on exit). |
| `--parallel` | `league.parallel` (off) | Run each learner in its own process (see below). |

The run directory holds `learners/<id>.pt` (each learner's latest weights, usable as `ckpt:` agent specs),
`snapshots/`, `state.json`, `replays/`, `report.html`, and three logs: `ratings.csv` (every member's rating after
each round: the learning curves), `learners.csv` (per-learner training metrics) and `games.csv` (lineup and scores
of every game).

The `league:` block:

| key | default | meaning |
|---|---|---|
| `num_envs` / `steps_per_round` | `32` / `32` | Games played side by side, and steps of each per round. |
| `budget_per_learner` | `1000000` | Decisions (engine steps for tree learners) each learner gets; the league ends when all have used theirs. |
| `snapshot_every` / `max_snapshots_per_learner` | `25` / `5` | Rounds between frozen snapshots of each learner, and how many are kept. |
| `anchors` / `fixed_anchor` | `[heuristic, random]` / `heuristic` | Bots that always sit in the pool; the fixed one is pinned at rating 25. |
| `anchor_seat_prob` / `snapshot_seat_prob` | `0.15` / `0.25` | Chance a seat goes to an anchor or a snapshot. |
| `checkpoint_every` / `log_every` / `print_every` | `25` / `1` / `10` | Rounds between checkpoints, log rows and leaderboard printouts. |
| `replay_every` / `max_replays` | `500` / `50` | Games between saved replays, and how many are kept (0 disables). |
| `report_every` | `100` | Rounds between rewrites of `report.html` (also written on exit; 0 disables). |
| `parallel` / `threads_per_learner` | `false` / `1` | Learners in their own processes, and torch threads in each. |
| `rating` | `{}` | Rating model options (`mu`, `sigma`, `beta`, `tau`, `kappa`). |

#### Watching a league: `league-report` and replays

```
python -m icecream_rl.experiments.run league-report RUN_DIR [--out FILE] [--recent N]
```

writes `report.html`, one self-contained page (no server, works offline, light and dark):

- **Ratings over time**, one line per learner, with the anchors as dashed references (the heuristic at 25).
- **Training reward over games**, each learner's rolling mean reward.
- **Win matrix:** how often each member finished ahead of each other member when they shared a table, over all games
  or the last `--recent` (2000). It shows what one rating number hides, such as A beating B, B beating C, and C
  beating A.
- **Against its past selves:** how often each learner beats its own snapshots; above 50% means it is still improving.
- **Leaderboard** with each learner's budget used, and the **replays**.

The league rewrites the report every `report_every` rounds, so you can keep it open and refresh it. Every
`replay_every`-th game is saved to `replays/` (rules, seed, players and actions, with the ratings at the time); open
them in the visualizer with `python run_visualizer.py --saved-dir RUN_DIR/replays` from the repository root.

#### Parallel learners

`league.parallel: true` (or `--parallel`) runs each learner in its own process. Profiling a round shows that the
games take only a few percent of the time; the learners' own work (DQN and NFSP gradient steps on every transition,
forward passes, updates, tree search) is the rest, so the league parallelises learners rather than tables:

- Policy requests go to every learner before any answer is read, so their forward passes run at once.
- Each learner learns from its transitions in the background, between requests, as in IMPALA-style actor-learner
  setups, so it may act on weights up to one round older than in-process (at most 256 transitions behind; every
  round end catches up).
- Tree learners' private training runs in the background during the next round, and is counted against their budget
  one round later. ESCHER and Deep CFR play their table games from a copy of their policy, refreshed every round.

Parallel runs are not reproducible run to run, since the overlap depends on timing. Leave `parallel` off when you
need exact reproducibility. Each learner process takes a few seconds to start and a few hundred MB of memory.

The gain is limited by the slowest learner and by physical cores, not by the CPU's thread count. Measured on a 4-core,
8-thread laptop that was also busy with other work: `league_4p.yaml` (five learners) ran about 1.5× faster, and
`league_rlcard_vs_openspiel.yaml` (nine learners, more processes than cores) about 1.1–1.2× faster. Expect more with
more physical cores, or with fewer and heavier learners.

## Playing against trained agents

```
python -m icecream_rl.play [options]
```

This starts the game's visualizer (the same one as `run_visualizer.py`) with your trained agents added as seat types in
its **New Game** dialog, next to Human, Heuristic Bot and Random Bot. By default it scans `./runs`: every run's
`final.pt`, or `ckpt_latest.pt` if the run hasn't finished, becomes one entry per seat, labelled like
`mappo_4p_hetero (mappo, ckpt_latest.pt#seat2)`.

| option | default | meaning |
|---|---|---|
| `--agent LABEL=SPEC` | none | Add any [agent spec](#agent-specs) as a seat type (repeatable), e.g. `--agent "best=ckpt:runs/x/final.pt#seat1"`. |
| `--runs-dir DIR` | `runs` | Where to look for runs. |
| `--no-scan` | off | Only offer the `--agent` entries. |
| `--temperature T` | `1` for NFSP/CFR, else `0` | Sampling temperature for checkpoint agents. |
| `--device D` | `cpu` | Torch device for checkpoint agents. |
| `--host`, `--port` | `127.0.0.1`, `8765` | Where to serve. The next free port is used if this one is taken. |
| `--saved-dir DIR` | `./saved_games` | Where saved replays go. |
| `--open-browser` | off | Open the page automatically. |

A checkpoint can only sit at a table with the player count and slot count it was trained for. Pick one for another
table and the dialog shows why it was refused.

The game package stays free of ML dependencies. Its server exposes `register_player_type(value, label, factory)`
and a `/api/player_types` endpoint, and `icecream_rl.play` registers the trained agents through them.

## Algorithms

| `algo.name` | what it trains | playable policy in the checkpoint |
|---|---|---|
| `ppo` | One policy, learning from seat 0. The other seats are played by the same network (self-play), or by [league](#league) opponents when a `league:` block is set. | the policy network |
| `a2c` | Like `ppo`, but with the plain policy-gradient objective, one gradient step per rollout and an unclipped value loss. | the policy network |
| `mappo` | Multi-agent PPO. `shared_policy: true` (default): one network plays every seat. `false`: one independent network, optimizer and buffer per seat. | one policy, or one per seat |
| `dqn` | Double DQN (adapted from RLCard). Epsilon-greedy over legal actions, with a replay memory and a target network. | the Q-network (greedy) |
| `nfsp` | Neural Fictitious Self-Play (adapted from RLCard). Each learner has a DQN best response and a supervised average policy. | the average policy (sampled) |
| `dmc` | Deep Monte-Carlo, DouZero's algorithm (adapted from RLCard). Q(s, a) is regressed onto each game's final reward. | the Q-network (greedy) |
| `cfr` | Chance-sampling CFR (adapted from RLCard): full-width regret minimization over information sets. Small rule variants only. | the average-policy table (sampled) |
| `tabular_q` | One-step Q-learning on a coarse abstract state, with one table shared by every seat. | the Q-table (greedy) |
| `imitation` | Behavioural cloning of a teacher agent, by default the heuristic. Use it to warm-start RL with [`init_from`](#init_from). | the policy network |
| `qpg` | Q-based policy gradient (Mean Actor-Critic), adapted from OpenSpiel. An actor and a critic that estimates Q for every action; the policy follows `Σ π(a)(Q(a) − baseline)`. | the policy network (sampled) |
| `rpg` | Regret policy gradient (OpenSpiel): minimizes `Σ relu(Q(a) − baseline)`, the policy's thresholded regrets. | the policy network (sampled) |
| `rm` | Regret-matching policy gradient (OpenSpiel): like QPG with only positive advantages. | the policy network (sampled) |
| `neurd` | Neural Replicator Dynamics (OpenSpiel): updates the logits themselves by the advantages, with thresholding. | the policy network (sampled) |
| `boltzmann_dqn` | Boltzmann DQN (OpenSpiel): trains as DQN; plays a softmax over Q weighted by a previous Q-network's softmax. | the Q-networks (sampled) |
| `os_mccfr` | Outcome-sampling Monte Carlo CFR (OpenSpiel): one sampled trajectory per traversal, with importance corrections. Tabular. | the average-policy table (sampled) |
| `es_mccfr` | External-sampling Monte Carlo CFR (OpenSpiel): explores every action of the updating player. Tabular; small rule variants only. | the average-policy table (sampled) |
| `deep_cfr` | Deep CFR (OpenSpiel): external-sampling traversals train advantage networks; a strategy network learns the average policy. Small rule variants only. | the strategy network (sampled) |
| `escher` | ESCHER (OpenSpiel): CFR without importance sampling, scoring actions with a learned history value function. One trajectory per traversal, so it runs on the full game. | the average-policy network (sampled) |
| `cfr_full`, `cfr_plus`, `dcfr` | Vanilla CFR, CFR+ and Discounted CFR, run by OpenSpiel's own solvers over the whole tree with exact chance (no sampling). Tiny variants only; needs `open_spiel`. | the average-policy table (sampled) |

`dqn`, `nfsp`, `dmc`, `boltzmann_dqn` and the policy-gradient family (`qpg`, `rpg`, `rm`, `neurd`) train **one
learner per seat by default**, as in RLCard and OpenSpiel; set `shared_policy: true` for one shared
learner. `seat_models` works with them too. They need a flat-observation model (`flat_mlp`, `gru_flat`, `lstm_flat`,
`dmc_mlp`), which is run without memory between decisions. In each learner's data, a decision's "next state" is that
seat's own next decision, and the final reward goes to every seat that played the game.

Every algorithm writes the same run directory, checkpoints and logs, and works with `eval`, `tournament`, `inspect`,
`ckpt:` specs and the visualizer.

### Algorithm options

Every option goes in the `algo:` block. All algorithms accept `device` (default `cpu`). The neural ones accept
`num_envs` (parallel games, default `16`) and `rollout_steps` (steps per game per update; the default is `32`, or `64`
for `ppo`/`a2c`).

**PPO, A2C and MAPPO**

| key | default (ppo / mappo) | meaning |
|---|---|---|
| `shared_policy` | – / `true` | MAPPO only: one network for all seats, or one per seat. |
| `epochs` | `4` (`a2c`: `1`) | Optimization passes over each rollout. |
| `lr` | `0.0003` | Learning rate. |
| `lr_schedule` | `constant` | `constant`, `linear_decay` or `cosine`, decaying to 0 over the step budget. |
| `optimizer_type` | `adam` | `adam`, `adamw` or `rmsprop`. |
| `weight_decay` | `0.0` | Optimizer weight decay. |
| `gamma` | `1.0` | Discount. `1.0` suits this game, since the score is only known at the end. |
| `gae_lambda` | `0.95` | GAE λ. |
| `clip_eps` | `0.2` | PPO clip range (also used for value clipping). |
| `clip_val_loss` | `true` (`a2c`: `false`) | Clip the value loss. |
| `c_v` | `0.5` | Value-loss weight. |
| `c_b` | `0.5` | Auxiliary belief-loss weight (models with a belief head). |
| `c_e` | `0.01` | Entropy bonus at the start of the run. |
| `c_e_end` | `c_e` | Entropy bonus at the end of the run (linear anneal). |
| `max_grad_norm` | `0.5` | Gradient clipping. |

PPO and MAPPO reward a seat with `(mean opponent score − own score) / 10` at the end of a game, plus a small
reward-shaping term during play, computed from that seat's own point of view. When a game ends, every seat that
played it gets the final result, not just the seat that made the last move.

**DQN** (RLCard's defaults)

| key | default | meaning |
|---|---|---|
| `shared_policy` | `false` | One Q-network per seat, or one shared. |
| `lr` | `0.00005` | Adam learning rate. |
| `replay_memory_size` | `20000` | Transitions kept (FIFO). |
| `replay_memory_init_size` | `100` | Transitions stored before training starts. |
| `train_every` | `1` | One gradient step every N transitions. |
| `batch_size` | `32` | Minibatch size. |
| `update_target_every` | `1000` | Gradient steps between target-network copies. |
| `discount` | `0.99` | Discount factor. |
| `epsilon_start` / `epsilon_end` / `epsilon_decay_steps` | `1.0` / `0.1` / `20000` | Linear exploration schedule over transitions fed. |
| `max_grad_norm` | none | Optional gradient clipping (RLCard has none). |

**NFSP** (RLCard's defaults)

| key | default | meaning |
|---|---|---|
| `shared_policy` | `false` | One learner per seat, or one shared. |
| `anticipatory_param` | `0.1` | Chance a seat plays its best response (rather than its average policy) for a whole game. |
| `reservoir_buffer_capacity` | `20000` | Best-response decisions kept for supervised learning (reservoir sampling). |
| `batch_size` / `train_every` / `min_buffer_size_to_learn` | `256` / `1` / `100` | Supervised (average-policy) updates. |
| `sl_learning_rate` | `0.005` | Average-policy learning rate (Adam). |
| `rl_learning_rate` | `0.1` | Best-response DQN learning rate. RLCard's default; very high for Adam, and `nfsp_2p.yaml` uses `0.0001`. |
| `q_model` | the `model` block | Optional separate architecture for the best-response Q-network. |
| `q_replay_memory_size`, `q_replay_memory_init_size`, `q_update_target_every`, `q_discount`, `q_batch_size`, `q_train_every` | `20000`, `100`, `1000`, `0.99`, `32`, `1` | The inner DQN, as above. |
| `q_epsilon_start` / `q_epsilon_end` / `q_epsilon_decay_steps` | `0.06` / `0` / `1000000` | Best-response exploration. |
| `max_grad_norm` | none | Optional gradient clipping for both networks. |

The `model` block is the average-policy network. Its weights are saved as the playable policy.

**DMC** (RLCard's defaults)

| key | default | meaning |
|---|---|---|
| `shared_policy` | `false` | One Q-network per seat, or one shared. |
| `exp_epsilon` | `0.01` | Exploration rate. |
| `unroll_length` × `batch_size` | `100` × `32` | Samples per learning step (RLCard's T × B). Each sample is used once. |
| `learning_rate`, `alpha`, `momentum`, `epsilon` | `0.0001`, `0.99`, `0`, `0.00001` | RMSprop settings. |
| `max_grad_norm` | `40` | Gradient clipping. |

Use `model: {name: dmc_mlp}`, RLCard's DMC network: an MLP over [observation ; one-hot action] that outputs one
value (`mlp_layers`, default five layers of 512). RLCard's DMC runs many actor processes. Here games are collected in
the training process, so expect lower throughput than DouZero.

**QPG, RPG, RM and NeuRD** (OpenSpiel's defaults)

| key | default | meaning |
|---|---|---|
| `shared_policy` | `false` | One actor and critic per seat, or one shared. |
| `batch_size` | `16` | Decisions (from finished games) gathered before each critic step; the dataset is then cleared. |
| `num_critic_before_pi` | `8` | Critic steps per policy step. |
| `critic_learning_rate` / `pi_learning_rate` | `0.01` / `0.001` | Learning rates. |
| `optimizer_str` | `sgd` | `sgd` or `adam`. |
| `entropy_cost` | `0.01` | Entropy bonus. |
| `additional_discount_factor` | `1.0` | Discount between a seat's own decisions. |
| `max_global_gradient_norm` | none | Optional gradient clipping. |
| `critic_model` | the `model` block | Architecture of the Q-critic (any flat model; its policy head is read as Q-values). |

The `model` block is the actor, and its weights are the playable policy. Differences from OpenSpiel: illegal actions
are masked out of the losses (OpenSpiel's code leaves them in), the entropy term is a bonus (OpenSpiel's PyTorch
losses add it to the minimized loss), and the actor and critic are separate networks rather than two heads on one
torso. `league_rlcard_vs_openspiel.yaml` uses Adam with lower rates, which suit this game better than SGD at 0.01.

**Boltzmann DQN**

Every DQN option, plus `eta` (default `1.0`, the softmax temperature) and `prev_q_update_every` (default `1000`
gradient steps between copies of the Q-network into the "previous" network its policy is weighted by).

**Tree search: `os_mccfr`, `es_mccfr`, `deep_cfr`, `escher`**

These learn by simulating the game themselves from fresh deals, not from the games they play. Their `--steps` budget
counts **engine steps** (`Game.step` calls) of those simulations, the unit the other algorithms' budgets use. In a
[league](#league-population-league) they play and are rated like everyone else, and between rounds train privately
on the same number of engine steps the game-playing learners just used (an overrun is carried to the next round).
Time spent fitting networks is not counted in engine steps, just as DQN's gradient steps are not.

All accept `max_nodes_per_traversal` (default `2000000`): a traversal that takes more engine steps stops with a clear
error. `es_mccfr` and `deep_cfr` explore every action of the traversing player and only fit small variants (see
`league_tiny2p.yaml`). `os_mccfr` follows one trajectory and runs anywhere, but its table gains about one entry per
engine step in the full game, so it needs a lot of memory there. `escher` follows one trajectory per traversal and is
the one that scales to the full game.

| algorithm | key | default | meaning |
|---|---|---|---|
| `os_mccfr` | `exploration` | `0.6` | Uniform mixing of the updating player's sampling policy. |
| `deep_cfr` | `num_traversals` | `20` | Traversals per player per iteration. |
| | `learning_rate` | `0.0001` | Adam, for the advantage and strategy networks. |
| | `batch_size_advantage` / `batch_size_strategy` | `1024` / `1024` | Minibatch sizes. |
| | `advantage_network_train_steps` / `policy_network_train_steps` | `100` / `100` | Steps per iteration. |
| | `memory_capacity` | `100000` | Reservoir size of each memory. |
| | `reinitialize_advantage_networks` | `true` | Retrain the advantage networks from scratch every iteration. |
| | `advantage_model` | the `model` block | Advantage network architecture. |
| `escher` | `value_traversals` / `regret_traversals` | `512` / `1024` | Traversals per player per iteration. |
| | `value_exploration` | `0.1` | Uniform mixing while gathering value data. |
| | `value_net` | `[256, 256]` | Hidden layers of the history value network. |
| | `*_batch_size` / `*_batch_steps` / `*_learning_rate` | OpenSpiel's | For `value`, `regret` and `avg_policy`. |
| | `memory_capacity` | `100000` | Reservoir size of each memory. |
| | `regret_model` | the `model` block | Regret network architecture. |

The `model` block is the playable policy: Deep CFR's strategy network, ESCHER's average-policy network. Each file's
header lists what differs from OpenSpiel; notably ESCHER advances its linear-CFR weight every iteration (OpenSpiel's
port leaves it at 1), and its value network reads the privileged full-state encoding plus the player's observation.

**Exact CFR: `cfr_full`, `cfr_plus`, `dcfr`** (needs `pip install -e "../game[openspiel]"`)

These run OpenSpiel's `CFRSolver`, `CFRPlusSolver` and `DCFRSolver` unchanged. The game tree is enumerated once with
every deal and draw as a chance node (weighted by the cards left), loaded as an OpenSpiel C++ game, and every
iteration is an exact full-width pass: no sampled deals, unlike `cfr` and the MCCFR learners. Information states are
the same flat-observation keys as `cfr`, so the result is an ordinary CFR table that loads with `ckpt:`, plays in
`eval` and `tournament`, and joins a league. Checkpoints hold the solver's regrets, so resuming continues exactly.

The budget counts tree nodes × players per iteration (one alternating pass per player). Only tiny variants fit: see
`exact_cfr_micro.yaml` (16k nodes, about 0.3 s per iteration). On it, after 100 iterations, NashConv is about 0.0027
for `cfr_full`, 0.00006 for `cfr_plus` and 0.000001 for `dcfr`.

| key | default | meaning |
|---|---|---|
| `nash_conv_every` | `10` | Iterations between exact NashConv measurements, logged as `nash_conv` (0 = off). |
| `max_nodes` | `2000000` | Refuse trees with more nodes than this, with a clear error. |
| `alpha` / `beta` / `gamma` | `1.5` / `0` / `2` | `dcfr` only: discounting of positive regrets, negative regrets and the average policy. |

**CFR**

| key | default | meaning |
|---|---|---|
| `iterations_per_step` | `1` | CFR iterations per `train_step` (one iteration = one traversal per player from a fresh deal). |
| `max_nodes_per_iteration` | `2000000` | Abort with a clear error if one traversal visits more nodes than this. |

CFR's budget (`--steps`) counts **game-tree nodes visited**, not game steps, and it needs no `model` block. Full-width
CFR explores every legal action at every node, so its cost grows exponentially with game length. Measured here:
`cfr_tiny.yaml` (2 slots, 4 turns, no powers) takes a few hundred nodes per traversal, and 4 slots without
powers/matching takes about 2,200 nodes at 4 turns and about 55,000 at 6. The full game with powers exceeds 2 million
nodes per traversal even at 4 turns.

**Tabular Q**

| key | default | meaning |
|---|---|---|
| `lr` | `0.1` | Step size. |
| `gamma` | `1.0` | Discount. |
| `epsilon` | `0.1` | Exploration while training (the saved agent plays greedily). |

**Imitation**

| key | default | meaning |
|---|---|---|
| `teacher` | `heuristic` | Any agent spec to copy, including `ckpt:…` to distil a trained policy. |
| `lr` | `0.001` | Adam learning rate. |
| `batch_size` / `updates_per_step` | `256` / `4` | Gradient steps after each rollout. |
| `buffer_size` | `50000` | Teacher decisions kept (FIFO). |

`metrics.csv` reports `accuracy`: how often the network's top action matches the teacher's.

## Experiment config reference

An experiment is one YAML file. Every block is optional except where noted.

```yaml
name: mappo_4p_hetero     # run name; default run directory is runs/<name>
seed: 0                   # optional: seeds model initialization

rules: { ... }            # the game variant
model: { ... }            # the network
seat_models: [ ... ]      # optional, per-seat training only
init_from: runs/x/final.pt  # optional: initial weights from a checkpoint
algo: { ... }             # the training algorithm (see Algorithms)
league: { ... }           # optional: play past snapshots and anchors
budget: { total_steps: 20000000 }
eval: { every: 500000, deals: 40, anchor_games: 40, seed: 98765 }
```

`seed` seeds Python, NumPy and torch before the models are built, and is also passed to trainers that take one.

### `rules`

These are the fields of `icecream.RuleConfig`. A checkpoint records a hash of its rules, and resuming under different
rules is refused because the action space and observation layout depend on them.

| key | default | meaning |
|---|---|---|
| `num_players` | `2` | Players at the table, 2–4. |
| `max_slots` | `4` | Maximum cards a player can hold. |
| `initial_slots` | `4` | Cards dealt to each player. Must be ≤ `max_slots`. |
| `initial_peeks` | `2` | Own cards each player may look at before play starts. |
| `powers_enabled` | `true` | Card powers (peeking, swapping) are active. |
| `matching_enabled` | `true` | Players may discard a card matching the discard pile. |
| `match_self` | `true` | Matching may use one's own cards. |
| `penalty_enabled` | `true` | A wrong match costs a penalty card. |
| `stop_enabled` | `true` | Players may call STOP to end the round. |
| `max_turns` | `100` | Turn limit before the game is ended. |

Lower score is better.

### `model`

`name` picks a registered architecture, and the remaining keys are passed to its constructor.

| name | observation | key parameters (defaults) |
|---|---|---|
| `flat_mlp` | flat | `hidden_dim` (256). No memory between turns. |
| `gru_flat` | flat | `hidden_dim` (256). Recurrent (GRU). |
| `lstm_flat` | flat | `hidden_dim` (256), `activation` (`relu`), `dropout` (0). |
| `composed` | flat or tokens | `encoder` {`type`: `flat_mlp`\|`deepsets`\|`gnn`\|`slot_transformer`, `d_model`}, `memory` {`type`: `gru`\|`lstm`, `hidden`}, `heads` {`policy`: `pointer`…, `value`: `privileged`…, `aux`: [`belief`]}, `activation`, `dropout`. |
| `deepsets_gru` | tokens | `d_model` (128), `d_rnn` (256), `max_players` (4), `max_slots` (6), `pooling` (`mean`), `activation`, `dropout`. |
| `relational_gnn` | tokens | `d_model` (128), `d_rnn` (256), `n_layers` (2), `max_players` (4), `max_slots` (6), `activation`, `dropout`. |
| `slot_transformer_gru` | tokens | `d_model` (128), `d_rnn` (256), `n_heads` (4), `n_layers` (2), `max_players` (4), `max_slots` (6). |
| `dmc_mlp` | flat | `mlp_layers` ([512] × 5). RLCard's DMC network: scores each (observation, action) pair. For `dmc`; it has no value head. |

The action space depends on the rules. For the flat-layout models (`flat_mlp`, `gru_flat`, `lstm_flat`, `composed`, `dmc_mlp`),
the pipeline always sets `num_players` and `max_slots` from the `rules` block, so you don't need to keep them in sync
yourself. Token models take `max_players`/`max_slots` as capacity limits, and the pipeline leaves them as written.

### `seat_models`

This applies only to per-seat training (`mappo` with `shared_policy: false`, or `dqn`/`nfsp`/`dmc` unless
`shared_policy: true`). It's a list of overrides
merged over the `model` block: entry `i` applies to seat `i` (the list wraps if it's shorter than the player count).
Every seat is built separately, so seats start from different random weights even without overrides.

```yaml
seat_models:
  - {name: gru_flat, hidden_dim: 256}
  - {name: gru_flat, hidden_dim: 128}
  - {name: flat_mlp, hidden_dim: 256}   # no memory, as a control
  - {name: lstm_flat, hidden_dim: 256}
```

Each seat's resolved config is saved in its checkpoints, so `ckpt:…#seatN` rebuilds the right architecture.

### `algo`

`name` picks the trainer. The other keys are its options; see [Algorithms](#algorithms).

### `league`

```yaml
league:
  snapshot_every: 250000   # steps between frozen snapshots of the current policies
  max_snapshots: 10        # snapshots kept in the pool (oldest dropped)
  self_play_ratio: 0.5     # per seat per game: the learner itself plays
  historical_ratio: 0.3    #   ...a random kept snapshot plays
  anchor_ratio: 0.2        #   ...the heuristic or random bot plays
  temperature: null        # snapshot sampling temperature (default: the algorithm's)
  seed: 0
```

Without a league, the learners only ever play their current selves, and a group of policies can drift into a narrow
style that beats each other but little else. With a league block, the pipeline freezes the current policies every
`snapshot_every` steps. Then, at the start of every training game, each seat is given to the learner, a past
snapshot or an anchor, with the three probabilities above (they must sum to 1). Seats played by snapshots or
anchors produce no training data. At least one seat of every game is always a learner. Until the first snapshot
exists, a "historical" draw means self-play.

- **PPO / A2C:** seats 1..P−1 are drawn from the league. Seat 0 is the learner.
- **MAPPO, DQN, NFSP, DMC, tabular Q:** every seat can be drawn.
- **CFR and imitation** don't use a league; the block is ignored with a note.

Snapshots are written to `<run dir>/league/snap_step<N>.pt`, and `--resume` reloads the newest `max_snapshots` of
them. `metrics.csv` gets a `league_size` column (the number of frozen policies in the pool).

### `init_from`

```yaml
init_from: runs/imitation_heuristic/final.pt        # or ...#seat2 for one seat of a per-seat checkpoint
```

Loads initial weights into the models before training starts. With a per-seat checkpoint and no `#seatN`, model k
gets seat k's weights (wrapping). Otherwise every model gets the selected policy. The architecture and rules must
match the checkpoint's. This only sets the starting weights: the step count, optimizer and schedules start fresh,
unlike `--resume`.

### `budget` and `eval`

| key | meaning |
|---|---|
| `budget.total_steps` | Default for `--steps`. |
| `eval.every` / `eval.deals` / `eval.anchor_games` / `eval.seed` | Defaults for `--eval-every`, `--eval-deals`, `--anchor-games`, `--eval-seed`. |

The `suite` and `duplicate` keys that appear in some example configs' `eval` blocks are not read by training.

### Included configs

In `src/icecream_rl/experiments/configs/`:

| file | setup |
|---|---|
| `gru_flat_ppo.yaml`, `lstm_flat_ppo.yaml`, `slot_transformer_ppo.yaml`, `deepsets_gru_ppo.yaml`, `relational_gnn_ppo.yaml`, `composed_ppo.yaml` | 2-player PPO with each architecture. |
| `mappo_gru_flat.yaml`, `mappo_slot_transformer.yaml` | 2-player MAPPO, shared policy. |
| `mappo_4p_hetero.yaml` | 4 players, four independent learners, 20M steps. |
| `sweep_example.yaml`, `mappo_sweep_example.yaml` | Sweep configs. |
| `dqn_2p.yaml`, `nfsp_2p.yaml` | 2-player DQN / NFSP, one learner per seat. |
| `dmc_4p.yaml` | 4-player Deep Monte-Carlo with `dmc_mlp`. |
| `cfr_tiny.yaml` | CFR on a small variant (2 slots, 4 turns, no powers). |
| `league_4p.yaml`, `league_rlcard_vs_openspiel.yaml`, `league_tiny2p.yaml` | Population leagues (`league` command). |
| `exact_cfr_micro.yaml` | Exact CFR+ through OpenSpiel on a tiny variant (1 slot, 1 turn, matching on), with NashConv. |
| `tabular_q_2p.yaml` | Tabular Q-learning. |
| `imitation_heuristic.yaml` | Behavioural cloning of the heuristic bot. |
| `ppo_league.yaml` | PPO against a league of its own snapshots and the anchors. |

## Run directories, resuming and logs

`train` writes everything into its run directory (`runs/<name>` unless you pass `--out`):

| file | contents |
|---|---|
| `ckpt_latest.pt` | Latest checkpoint. Overwritten every `--ckpt-every` steps and on exit. `--resume` reads it. |
| `ckpt_step<N>.pt` | Kept snapshots, every `--snapshot-every` steps. |
| `final.pt` | Written once when the budget is reached. |
| `config_used.yaml` | The config, the resolved per-seat model configs, the options and the rules hash. |
| `state.json` | Step count, why the run stopped, and elapsed time for the last session. |
| `metrics.csv` | One row per update. Columns that don't apply to the algorithm are left empty. Shared: `loss`, `lr`, `league_size`. PPO/A2C: `policy_loss`, `value_loss`, `entropy_coeff`. DQN/NFSP: `epsilon`, `rl_loss`, `sl_loss`. CFR: `iteration`, `infosets`. Tabular Q: `states`. Imitation: `accuracy`, `samples`. Per seat (`p<seat>_…`): `loss`, `policy_loss`, `value_loss`, `entropy`, `reward` (mean final reward of recent games), `samples`, `q_loss`, `sl_loss`. |
| `eval.csv` | One row per evaluation. Per-seat runs also include `seat<i>_winrate` / `seat<i>_score` from the seat-rotated match between the policies. All runs include `<policy>_vs_heuristic_*` and `<policy>_vs_random_*`, and `<policy>_vs_prev_*` / `<policy>_vs_half_*` against the run's own kept snapshots, with `prev_step` / `half_step` naming the snapshot used. |
| `league/snap_step<N>.pt` | League snapshots, when the config has a `league:` block. |
| `action_mix.csv` | For each update and seat (not for CFR), the fraction of actions in each family: draw, stop, discard, replace, peek_own, peek_other, swap_pair, q_decide, pass, match. Policies with similar win rates often differ sharply here. |

The anchor matchups are 2-player duplicate-deal matches in 2-player rules. With more players, the policy plays at a
table where the anchor bot fills every other seat.

The past-snapshot matches show whether a policy still beats its older selves, which the anchors can't once it has
saturated against them. Each policy plays its own policy from a `ckpt_step<N>.pt` snapshot, which fills every other
seat, at `--anchor-games` games. `prev` is the newest snapshot and `half` is the one nearest half the current step
count; beating `prev` while losing to `half` means the run is cycling rather than improving. The columns stay empty
until the first snapshot exists, so they need `--snapshot-every` to be on, and a run resumed onto an `eval.csv` from
before these columns existed prints the results but doesn't log them.

Resuming continues the step count, the LR and entropy schedules, and every seat's optimizer state (for DQN and NFSP,
also the target networks and counters). The replay memory, reservoir and DMC buffers are not saved; they refill after
a resume. The CSVs are appended to, not restarted, and keep their original columns. A checkpoint can't be resumed
under rules that hash differently.

## Agent specs

Anywhere an agent is named (`eval`, `tournament`, `build_agent()`):

| spec | agent |
|---|---|
| `random`, `heuristic`, `card_counting` | Rule-based bots. |
| `ismcts`, `determinized_mc` | Search bots. Parameters: `ismcts:n_worlds=16,rollout_depth=20`. |
| `tabular_q`, `llm`, `remote` | Other registered agents (an untrained `tabular_q` plays from an empty table). |
| `ckpt:PATH` | A trained policy from any algorithm (seat 0 of a per-seat checkpoint). |
| `ckpt:PATH#seat2` (or `#2`) | One seat's policy from a per-seat checkpoint. |

Checkpoint agents are rebuilt from the model config saved in the checkpoint, so a 4-player policy comes back with its
4-player action space. CFR and tabular-Q checkpoints come back as table agents. NFSP and CFR policies sample their
action (temperature 1) by default; everything else plays greedily. For older PPO checkpoints that didn't save a
config, the model is rebuilt from the recorded class name and size. Run `inspect` to see the specs available in a
checkpoint.

## Benchmark suites

| suite | players | rules |
|---|---|---|
| `core2p` | 2 | full rules, 4 slots |
| `ablation_rules` | 2 | powers and matching off |
| `robustness` | 2 | 6 slots, penalties on |
| `nplayer` | 3 | full rules, 4 slots |
| `core4p` | 4 | full rules, 4 slots (same as `mappo_4p_hetero.yaml`) |

## Python API

```python
from icecream_rl.experiments.pipeline import build_run, train, TrainOptions, evaluate
from icecream_rl.experiments.store import load_config, load_agent_checkpoint, checkpoint_info
from icecream_rl.arena import Arena, MultiplayerArena, multiplayer_round_robin, get_benchmark_rules

setup = build_run(load_config("src/icecream_rl/experiments/configs/mappo_4p_hetero.yaml"), max_steps=100_000)
result = train(setup, TrainOptions(out_dir="runs/scratch", eval_every=50_000))

seat2 = load_agent_checkpoint("runs/scratch/ckpt_latest.pt#seat2")

# A league can also be attached by hand:
from icecream_rl.league import LeagueConfig, SnapshotLeague
league = SnapshotLeague(LeagueConfig(max_snapshots=5))
setup.trainer.set_league(league)
```

- `build_run(cfg, max_steps=None, device=None, algo_defaults=None)` returns a `RunSetup` (`rules`, `model_cfgs`,
  `trainer`, `max_steps`).
- `train(setup, TrainOptions(...))` runs the loop. `TrainOptions` fields mirror the `train` options.
  `out_dir=None` trains without writing anything.
- `evaluate(trainer, rules, eval_deals, anchor_games, eval_seed)` returns one row of evaluation results.
- `MultiSeatCollector` (`rollout/multiseat.py`) turns a batch of games into per-seat transitions, each paired with
  that seat's own next decision. DQN, NFSP, DMC, tabular Q and imitation use it, and it's a good base for new
  value-based or tabular algorithms. Register a trainer with `@register_trainer("name")`.
- `MultiplayerArena(rules, n_deals, seed).play(agents, names)` runs a seat-rotated P-player match.
  `Arena(rules, n_games, duplicate_deals, seed).play(a, b)` runs a 2-player duplicate-deal match.

## Tests

```bash
python -m pytest -q                          # everything
python -m pytest tests/test_four_player.py   # before starting a long 4-player run
python -m pytest tests/test_pipeline.py      # pipeline, checkpoints, multiplayer CLI paths
python -m pytest tests/test_algorithms.py    # every algorithm, the league, the visualizer hook
```

## Credits

DQN, NFSP, CFR and DMC are adapted from [RLCard](https://github.com/datamllab/rlcard) (DATA Lab at Texas A&M
University; MIT and Apache-2.0). The DMC code is also by the DouZero team at Kwai, and NFSP builds on DeepMind's
implementation. QPG, RPG, RMPG, NeuRD, Boltzmann DQN, outcome- and external-sampling MCCFR, Deep CFR and ESCHER are
adapted from
[OpenSpiel](https://github.com/google-deepmind/open_spiel) (DeepMind; Apache-2.0). Each adapted file keeps its
original copyright and license notice and says what was changed. `cfr_full`, `cfr_plus`, `dcfr` and the
exploitability measure call OpenSpiel itself, as an optional dependency.
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) lists the files, licenses (full texts in [`licenses/`](licenses/)),
the RLCard and OpenSpiel citations and the algorithm papers.
