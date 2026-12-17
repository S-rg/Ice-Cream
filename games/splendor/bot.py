"""A hand-written Splendor player, as a yardstick for trained bots.

It looks one move ahead: each legal action is played on a copy of the game, redealt from the bot's own view
(``determinize``) so it never sees the deck order or other players' hidden reserved cards, and the position
after it is scored for the bot. The score adds

- points;
- bonuses, worth less as the game goes on (a discount pays off only on later purchases);
- progress towards each noble on offer;
- the best cards in reach (face-up ones the bot could already see, and its own reserved ones): each is worth
  its points plus how useful its bonus colour is, discounted by the turns of gem-taking it still needs;
- a little for each token, more for gold, and a little less for each reserved card.

Discards and the choice of noble come out of the same score. Use it by import path, for instance
``Player("tabletop_games.splendor.bot:HeuristicBot")`` or the spec ``"tabletop_games.splendor.bot:HeuristicBot"``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from tabletop_rl.agents.base import Agent, AgentCaps, DecisionContext
from tabletop_games.splendor.cards import GOLD
from tabletop_games.splendor.game import MAIN


class HeuristicBot(Agent):
    caps = AgentCaps(needs_game=True, stochastic=True)

    def __init__(self, points: float = 1.0, bonus: float = 0.4, noble: float = 0.5, prospect: float = 0.8,
                 discount: float = 0.6, colour: float = 0.5, token: float = 0.05, gold: float = 0.1,
                 reserve: float = 0.1, depth: int = 2, immediate: float = 0.1, noise: float = 1e-3,
                 seed: Optional[int] = None, name: str = "splendor_heuristic") -> None:
        self.depth, self.immediate = int(depth), float(immediate)
        self.w_points, self.w_bonus, self.w_noble, self.w_prospect = points, bonus, noble, prospect
        self.discount, self.w_colour, self.w_token, self.w_gold, self.w_reserve = discount, colour, token, gold, reserve
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.name = name

    def act(self, obs, mask: np.ndarray, ctx: DecisionContext) -> int:
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            return int(legal[0])
        game, me = ctx.game, ctx.player
        rng = getattr(self, "rng", None) or ctx.rng
        world = game.determinize(me, rng)
        visible = {c for row in game.board for c in row if c >= 0}
        use = self._colour_use(game, me, visible)
        best, best_a = -np.inf, int(legal[0])
        for a in legal:
            g = world.clone()
            g.step(int(a))
            v, g = self._finish_turn(g, me, visible, use)
            if self.depth > 1 and not g.done:
                v = max(v, self._next_turn(g, me, visible, use)) + self.immediate * v
            v += self.noise * rng.random()
            if v > best:
                best, best_a = v, int(a)
        return best_a

    def _finish_turn(self, g, me: int, visible: set[int], use: list[float]):
        """The score and position once the rest of this turn (discards, the choice of noble) is played greedily:
        taking gems only to discard them is then worth nothing."""
        while not g.done and g.current_player() == me and g.phase != MAIN:
            best, best_g = -np.inf, None
            for a in np.flatnonzero(g.legal_mask()):
                h = g.clone()
                h.step(int(a))
                v = self.value(h, me, visible, use)
                if v > best:
                    best, best_g = v, h
            g = best_g
        return self.value(g, me, visible, use), g

    def _next_turn(self, g, me: int, visible: set[int], use: list[float]) -> float:
        """The best score after one more turn of the bot's own, as if the others passed (planning two turns ahead
        finds cards worth saving for)."""
        g.player, g.phase = me, MAIN
        best = -np.inf
        for a in np.flatnonzero(g.legal_mask()):
            h = g.clone()
            h.step(int(a))
            best = max(best, self._finish_turn(h, me, visible, use)[0])
        return best

    # ------------------------------------------------------------ scoring

    @staticmethod
    def _colour_use(game, me: int, visible: set[int]) -> list[float]:
        """How much a bonus of each colour would help: the gems still owed for visible cards (weighted by their
        points) and for nobles, as a share of the most-wanted colour."""
        bon = game.bonuses[me]
        demand = [0.0] * 5
        cards = list(visible) + [c for c, _ in game.reserved[me]]
        for c in cards:
            card = game.cards[c]
            w = 1.0 + card.points
            for k in range(5):
                gap = card.cost[k] - bon[k]
                if gap > 0:
                    demand[k] += w * gap
        for pid in game.noble_slots:
            if pid >= 0:
                need = game.nobles[pid].need
                for k in range(5):
                    gap = need[k] - bon[k]
                    if gap > 0:
                        demand[k] += 3.0 * gap
        top = max(demand) or 1.0
        return [d / top for d in demand]

    def value(self, g, me: int, visible: set[int], use: list[float]) -> float:
        if g.done:
            return 100.0 * float(g.returns()[me]) + g.points[me]
        pts, bon, tok = g.points[me], g.bonuses[me], g.tokens[me]
        win = g.win_points
        v = self.w_points * pts
        v += self.w_bonus * sum(bon) * max(0.0, 1.0 - pts / win)
        for pid in g.noble_slots:
            if pid >= 0:
                need = g.nobles[pid].need
                total = sum(need)
                missing = sum(max(0, need[k] - bon[k]) for k in range(5))
                v += self.w_noble * g.nobles[pid].points * (1.0 - missing / total) ** 2
        cards = [c for row in g.board for c in row if c in visible] + [c for c, _ in g.reserved[me]]
        best = []
        for c in cards:
            card = g.cards[c]
            short, widest = 0, 0
            for k in range(5):
                gap = card.cost[k] - bon[k] - tok[k]
                if gap > 0:
                    short += gap
                    widest = max(widest, gap)
            short = max(0, short - tok[GOLD])
            turns = max(-(-short // 3), -(-widest // 2)) if short else 0
            worth = card.points + self.w_colour * use[card.bonus]
            best.append(worth * self.discount ** (turns + 1))
        best.sort(reverse=True)
        v += self.w_prospect * sum(w * b for w, b in zip((1.0, 0.5, 0.25), best))
        v += self.w_token * sum(tok[:5]) + self.w_gold * tok[GOLD]
        v -= self.w_reserve * len(g.reserved[me])
        return v
