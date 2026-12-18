"""Splendor run 1: the first long AlphaZero run on 4-player Splendor (one ~11-hour Kaggle session, 2 x T4).

    tabletop-rl kaggle submit runners/splendor_alphazero_run1.py --hours 11
    tabletop-rl kaggle watch splendor-az-run1          continue in another session if this one is cut short
    python runners/splendor_eval.py ckpt:runs/kaggle/splendor-az-run1/.../ckpt_step....pt     rate a snapshot

What it tests
-------------
Whether plain AlphaZero (its usual loss, below) with 16,384 games searched at once on the GPU and a 3-layer MLP
keeps improving over many hours on 4-player Splendor, or stalls. The 2-hour pilots (December 2026, same
settings at 4,096 / 8,192 / 16,384 games) all learned to beat random play (96-98% of tables) but not yet the
one-move-lookahead bot (9.5% / 31% / 25% of tables against three of them, 25% being even), and the value
loss had barely moved (below). This run is 5-6 times longer at the best pilot setting, and should show which:
more training fixes it, or the loss, the batch size or the model needs to change.

What to watch
-------------
- value_loss (metrics.csv). Always predicting 0 for every seat scores about 0.33 (one winner at +1, three
  losers at -1/3); the pilots sat at 0.29, so the network barely knew who was winning. Falling well below,
  towards 0.2, means it is learning to judge positions; flat at 0.29 for hours points at the loss or the model.
- policy_loss: the cross-entropy to the search's targets; it rises early as the search sharpens, then should
  fall.
- eval.csv: the raw network (no search) against 3 one-move-lookahead bots, about every 20 minutes (40 tables:
  +-13%, so read the trend). Snapshots every 15 minutes, rated afterwards with splendor_eval.py against both
  hand-written bots: the target is to beat 3 two-turn-planning bots (``HeuristicBot``) clearly.

The choices, and why
--------------------
Game: 4 players, the count we want a bot for. Training on 2 players first was considered, but the GPU search
makes 4-player games fast enough to train on directly, and the observation's size depends on the player
count.

Loss: AlphaZero's, unchanged: cross-entropy between the network's policy and the search's improved policy
(Gumbel MuZero's, not raw visit counts), plus c_v x the mean squared error between the value head and the
game's result for every seat, rotated so index 0 is the player to move (the ValueVector head: in a 4-player
game "how am I doing" needs every seat's result, not one number). c_v = 1, the usual weight: the run tests
whether the plain loss learns, before reweighting it.

Games searched at once: 16,384. In the pilots 4,096 stalled at ~9.8 points a game within an hour; 8,192 and
16,384 were level after 2 hours and still improving, 16,384 ahead early. 16,384 plays the most games per
second (8,600 decisions/s with training on 2 T4s, the GPUs still only ~30% busy), and its replay memory, the
largest here, fits easily in Kaggle's ~29 GB of RAM (~9 GB).

Training per position: each step plays 8 moves in every game (131,072 decisions), then trains on 128 batches
of 1,024, the same number of positions: every position is trained on about once. Set this way the training
grows with the batch size, so the pilots compared batch sizes fairly; training costs only ~10-20% of the
self-play time.

Replay memory: 200 positions per game slot (3.3M), about 1.5 rounds of games (a 4-player game is ~130
decisions): the network trains on recent games without forgetting the previous round at once. Training starts
at 100k positions. Checkpoints leave the replay memory out (``checkpoint_replay=False``): at 9 GB, writing it
hourly would risk the machine's memory, and a resumed session refills it within minutes.

Model: an MLP of 3 layers of 512, shared by the policy and value heads. The observation is a flat vector
(bank, every player's tokens, bonuses and points, the reserved and face-up cards, nobles: 460 numbers), with
no grid for a CNN to use; 3 x 512 is big enough to fit card-by-card interactions while keeping a forward pass
over 16,384 positions cheap. Not yet compared with other sizes.

Search: 32 simulations per move with Gumbel MuZero selection, which improves the policy even with few
simulations (its targets come from the search's improved policy, not visit counts). The first 15 moves of a
game are sampled from the search for variety (all 16,384 games would otherwise open alike); later moves take
the search's choice. Hidden cards (the decks' order, others' face-down reserves) are redealt before each search
from the mover's point of view.

Optimiser: Adam, learning rate 1e-3, weight decay 1e-4 (the library's defaults), no schedule: a constant rate
is simplest to read for a first long run.

Opponents: pure self-play: all four seats are the current network. A fixed opponent such as the hand-written
bot would teach the network to exploit that bot; self-play raises the bar as the network improves. The
hand-written bots are only for measuring.
"""

import functools

from tabletop_games.splendor import Splendor
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import AlphaZero
from tabletop_rl.models import MLP, ActorCritic, Critic, ValueVector
from tabletop_rl.players import Player

GAMES = 16_384                 # games searched at once, split over the GPUs
MOVES_PER_STEP = 8             # moves played in every game per training step
BATCH = 1_024                  # positions per gradient step
DECISIONS_PER_MINUTE = 500_000  # ~8,600/s on Kaggle's 2 x T4 with training (pilot), for the intervals below

SIMPLE_BOT = Player("tabletop_games.splendor.bot:HeuristicBot", depth=1)

alphazero = AlphaZero(
    model=ActorCritic(encoder=MLP(hidden=[512, 512, 512]), critic=Critic(heads=[ValueVector()])),
    tensor_search=True,
    num_envs=GAMES,
    rollout_steps=MOVES_PER_STEP,
    simulations=32,
    selection="gumbel",
    temperature_moves=15,
    batch_size=BATCH,
    updates_per_step=GAMES * MOVES_PER_STEP // BATCH,  # trains on each position about once
    replay_size=200 * GAMES,
    min_replay=100_000,
    lr=1e-3,
    c_v=1.0,
    checkpoint_replay=False,
)

arena = Arena(
    functools.partial(Splendor, num_players=4), alphazero,
    name="splendor_az_run1", seed=1, max_steps=10**11,  # stopped by the session's hours, not steps
    eval=Eval(every=20 * DECISIONS_PER_MINUTE, deals=10, against=[SIMPLE_BOT]),
    snapshot_every=15 * DECISIONS_PER_MINUTE,
    ckpt_every=30 * DECISIONS_PER_MINUTE,  # for resuming if Kaggle ends the session early
    progress="log", print_every=10,
)

if __name__ == "__main__":
    arena.main()
