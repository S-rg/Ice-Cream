"""The hand-written Splendor bot: it plays legal moves, beats random play, sees only what its seat may see,
and loads by import path."""

import functools

import numpy as np

from tabletop_rl.agents.base import DecisionContext
from tabletop_rl.agents.registry import build_agent
from tabletop_rl.arena import head_to_head
from tabletop_games.splendor import Splendor
from tabletop_games.splendor.bot import HeuristicBot
from tabletop_games.splendor.game import RESERVE_DECK

SPEC = "tabletop_games.splendor.bot:HeuristicBot"


def test_loads_by_import_path_with_settings():
    bot = build_agent(SPEC + ":depth=1,discount=0.5")
    assert isinstance(bot, HeuristicBot) and bot.depth == 1 and bot.discount == 0.5


def test_beats_random_play_at_four_players():
    r = head_to_head(functools.partial(Splendor, num_players=4), HeuristicBot(depth=1), build_agent("random"),
                     deals=2)
    assert r.win_rate[0] == 1.0


def test_two_turn_planning_finishes_a_game_against_itself():
    g = Splendor(3)
    g.reset(4)
    bots = [HeuristicBot(seed=i) for i in range(3)]
    for p, b in enumerate(bots):
        b.reset(p, g.spec, p)
    while not g.is_terminal():
        p = g.current_player()
        m = g.legal_mask()
        a = bots[p].act(g.observation(p), m, DecisionContext(p, g.spec, bots[p].rng, g))
        assert m[a]
        g.step(a)
    assert not g.truncated and max(g.points) >= g.win_points


def _positions_with_hidden_reserves(n=4, seed=0, count=12):
    """Positions in which some other player holds a card reserved face down."""
    g = Splendor(n)
    g.reset(seed)
    rng = np.random.default_rng(seed)
    out = []
    while not g.is_terminal() and len(out) < count:
        p = g.current_player()
        m = g.legal_mask()
        if any(h for q in range(n) if q != p for _, h in g.reserved[q]) and m.sum() > 1:
            out.append(g.clone())
        deck = [a for a in range(RESERVE_DECK, RESERVE_DECK + 3) if m[a]]
        g.step(deck[0] if deck and rng.random() < 0.3 else int(rng.choice(np.flatnonzero(m))))
    return out


class _SeatView:
    """The live game as one seat may see it: no decks, no copies of the whole game, and other players'
    face-down cards blanked out. Only determinize (which redeals what the seat cannot see) reaches the rest."""

    def __init__(self, game, seat):
        self._game, self._seat = game, seat
        self.reserved = [[(c, h) if q == seat or not h else (None, h) for c, h in game.reserved[q]]
                         for q in range(game.n)]

    def determinize(self, player, rng):
        assert player == self._seat
        return self._game.determinize(player, rng)

    def __getattr__(self, name):
        if name in ("decks", "clone", "rng", "_draw_rng", "_draw", "history", "state_observation"):
            raise AssertionError(f"the bot read {name}, which its seat cannot see")
        return getattr(self._game, name)


def test_sees_only_what_its_seat_may_see():
    positions = _positions_with_hidden_reserves()
    assert len(positions) >= 8
    for g in positions:
        p = g.current_player()
        view = _SeatView(g, p)
        bot = HeuristicBot(seed=7)
        bot.reset(p, g.spec, 7)
        a = bot.act(g.observation(p), g.legal_mask(), DecisionContext(p, g.spec, bot.rng, view))
        assert g.legal_mask()[a]
