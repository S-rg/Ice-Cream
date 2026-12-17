"""AlphaZero on 4-player Splendor, self-play searched on the GPU (``tensor_search``), sized for a Kaggle machine
(2 x T4, 4 vCPUs).

SPLENDOR_GAMES (default 8192) sets how many games are searched at once; the rest scales with it so runs of
different sizes train alike:

- each training step plays 8 moves in every game, then trains on as many positions as it played (batches of
  1024), so every position is trained on about once;
- the replay memory holds about 1.5 rounds of games (200 positions per game slot; a 4-player game is ~130
  decisions);
- a snapshot (no replay memory: for play and rating) about every 10 minutes and a quick evaluation of the raw
  network against 3 one-move-lookahead bots about every 20 (Kaggle speeds: ~0.6 decisions/s per game slot).

    SPLENDOR_GAMES=4096 python runners/splendor_alphazero.py --max-hours 2
    tabletop-rl kaggle submit runners/splendor_alphazero.py --hours 11
    python runners/splendor_eval.py ckpt:runs/splendor_alphazero/ckpt_step....pt     rate a snapshot
"""

import functools
import os

from tabletop_games.splendor import Splendor
from tabletop_rl.arena import Arena, Eval
from tabletop_rl.learners import AlphaZero
from tabletop_rl.models import MLP, ActorCritic, Critic, ValueVector
from tabletop_rl.players import Player

GAMES = int(os.environ.get("SPLENDOR_GAMES", 8192))
MOVES_PER_STEP = 8
BATCH = 1024
PER_10_MIN = 360 * GAMES  # decisions in about 10 minutes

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
    updates_per_step=GAMES * MOVES_PER_STEP // BATCH,
    replay_size=200 * GAMES,
    min_replay=min(100_000, 100 * GAMES),
    lr=1e-3,
)

arena = Arena(
    functools.partial(Splendor, num_players=4), alphazero,
    name="splendor_alphazero", seed=0, max_steps=10**11,
    eval=Eval(every=2 * PER_10_MIN, deals=10, against=[SIMPLE_BOT]),
    snapshot_every=PER_10_MIN,
    ckpt_every=6 * PER_10_MIN,  # with the replay memory, to resume (--resume): large at many games
    progress="log", print_every=10,
)

if __name__ == "__main__":
    arena.main()
