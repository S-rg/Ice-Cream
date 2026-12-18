"""Splendor run 2: run 1's network trained on, with a reward for finishing place and points, a deeper search,
and early stopping judged with search (4 players, Kaggle, 2 x T4).

    tabletop-rl kaggle submit runners/splendor_alphazero_run2.py --data RUN1_FINAL --hours 11.5
    tabletop-rl kaggle watch splendor-az-run2          continue in another session until it stops
    python runners/splendor_eval.py "mcts:simulations=128,selection=gumbel,net=ckpt:SNAPSHOT"    rate afterwards

RUN1_FINAL is runs/kaggle/splendor-az-run1/output/splendor-az-run1/ckpt_step334495744.pt; on Kaggle it is read
from $TABLETOP_RL_DATA.

What run 1 taught (December 2026)
---------------------------------
- Rated by its raw moves, run 1 looked stuck after 2 hours at about the one-move bot's strength. Rated playing
  with search (128 simulations) against three two-turn-planning bots (``HeuristicBot``, 25% = even), its
  network went 25% (2 h) -> 42.5% (4 h) -> 35-39% (6-8 h) -> 47.5% (11 h): it improved until ~4 hours, then
  held. The raw policy hides what the search adds, so in-run checks and stopping must use search.
- Its value loss (~0.29 against 0.33 for always predicting a draw) is not a bug or an undersized network: on
  3M of its own positions, fresh networks (bigger, longer, with extra affordability inputs) never beat it on
  held-out games and memorised the ~28,500 game results instead. Who wins a 4-player game is mostly still open
  early on; one result per game is little to learn from.

What it tests
-------------
Whether, from run 1's network, (1) a reward that grades every seat instead of only naming a winner, and (2)
twice the search per move during self-play, get past run 1's plateau, as measured by the network playing
with search against the planning bot and against its own best earlier version.

The choices, and why
--------------------
Starting point: run 1's final network (``init_from``), not a fresh one: it took run 1 about 4 hours to get
there, and nothing here changes the network's shape or inputs. The replay memory starts empty (checkpoints
leave it out) and refills in minutes; the optimiser starts afresh.

Reward: ``rank_points`` (see ``tabletop_games.splendor.game``): 0.75 x a score for finishing place (1st 1,
2nd 1/3, 3rd -1/3, 4th -1; tied places share) + 0.25 x (points - the table's mean points) / 15. Still zero-sum,
and a better place always outweighs any points margin, so winning stays the goal; but the value head now learns
four graded results per game instead of one winner and three identical losers, and a seat that cannot win is
still taught to finish second rather than last. Run 1's evaluations count wins, which this does not change.

Search: 64 simulations per move in self-play (run 1: 32). Playing with 128 made run 1's network far stronger
than its raw moves, so the search adds a lot; deeper search gives the policy better targets. It roughly halves
self-play speed (the network is most of the search's cost), which is the price.

Learning rate: 5e-4 (run 1: 1e-3), as the network is already trained and only the reward's scale changes;
Adam, weight decay 1e-4, no schedule.

Evaluation, every ~60 minutes: the network playing with 64-simulation Gumbel search (as in self-play), 15
deals x 4 seats = 60 tables against three planning bots and 60 against three copies of the best network so far
(also with search). The first is at the start, so run 1's network is the first "best". 60 tables measure a
win rate to about +-11% (one standard deviation ~6%). Games are split over Kaggle's 4 CPUs; an evaluation
takes ~10 minutes, while training waits.

Early stopping: an evaluation is progress if the network beats the best one in at least 35% of tables (25% is
even), or beats the best win rate seen against the planning bot by 10 points; the current network then
becomes the best. Three evaluations in a row without progress (~3 hours) stop the run, but not in the first 3
hours. On a true plateau a fluke counts as progress only ~4% of the time per comparison, so the run stops
within a few hours of its last real gain rather than spending the week's quota. The best network is kept in
``eval/best.pt``.

Unchanged from run 1 (see runners/splendor_alphazero_run1.py for the reasons): 16,384 games searched at once;
8 moves per game per step and 128 batches of 1,024 (each position trained on about once); replay memory 200 x
games; Gumbel selection with the first 15 moves sampled; hidden cards redealt before each search; MLP 3 x 512
with a value per seat; pure self-play (the bots only measure).

Afterwards: rate the snapshots (every 30 minutes) and ``eval/best.pt`` with splendor_eval.py, with search,
against both hand-written bots, run 1's final network and each other.
"""

import functools
import os

from tabletop_games.splendor import Splendor
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import AlphaZero
from tabletop_rl.models import MLP, ActorCritic, Critic, ValueVector
from tabletop_rl.players import Player

RUN1_FINAL = os.path.join(os.environ.get("TABLETOP_RL_DATA", "runs/kaggle/splendor-az-run1/output/splendor-az-run1"),
                          "ckpt_step334495744.pt")

GAMES = 16_384                 # games searched at once, split over the GPUs
MOVES_PER_STEP = 8             # moves played in every game per training step
BATCH = 1_024                  # positions per gradient step
DECISIONS_PER_MINUTE = 270_000  # estimate: run 1's ~500k/min at 32 simulations, about halved at 64

PLANNING_BOT = Player("tabletop_games.splendor.bot:HeuristicBot")
SEARCH = Player("mcts", simulations=64, selection="gumbel")

alphazero = AlphaZero(
    model=ActorCritic(encoder=MLP(hidden=[512, 512, 512]), critic=Critic(heads=[ValueVector()])),
    init_from=RUN1_FINAL,
    tensor_search=True,
    num_envs=GAMES,
    rollout_steps=MOVES_PER_STEP,
    simulations=64,
    selection="gumbel",
    temperature_moves=15,
    batch_size=BATCH,
    updates_per_step=GAMES * MOVES_PER_STEP // BATCH,  # trains on each position about once
    replay_size=200 * GAMES,
    min_replay=100_000,
    lr=5e-4,
    c_v=1.0,
    checkpoint_replay=False,
)

arena = Arena(
    functools.partial(Splendor, num_players=4, reward="rank_points"), alphazero,
    name="splendor_az_run2", seed=2, max_steps=10**11,  # stopped early or by the session's hours, not steps
    eval=Eval(every=60 * DECISIONS_PER_MINUTE, deals=15, against=[PLANNING_BOT], search=SEARCH, jobs=4,
              vs_best=True, stop={"patience": 3, "margin": 0.1, "min_hours": 3}),
    snapshot_every=30 * DECISIONS_PER_MINUTE,
    ckpt_every=30 * DECISIONS_PER_MINUTE,  # for resuming if Kaggle ends the session early
    progress="log", print_every=10,
)

if __name__ == "__main__":
    arena.main()
