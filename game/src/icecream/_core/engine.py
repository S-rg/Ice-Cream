"""The Ice Cream Game state machine and engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from icecream._core.actions import ActionLayout, legal_mask
from icecream._core.cards import (
    COPIES_PER_RANK,
    EMPTY,
    NONE_CARD,
    NUM_RANKS,
    UNKNOWN,
    card_value,
    create_deck,
)
from icecream._core.config import RuleConfig
from icecream._core.events import PublicEvent
from icecream._core.phases import Phase
from icecream._core.powers import get_power_phase
from icecream._core.state import GameState
from icecream.infoset import InfoSet


@dataclass
class StepResult:
    events: list[PublicEvent]
    done: bool
    returns: Optional[np.ndarray] = None


class Game:
    """Single-game state machine and simulation engine.

    By default the deck is shuffled at :meth:`reset` and cards come off it in
    order. With ``explicit_chance=True`` (for solvers that enumerate chance,
    such as OpenSpiel's), every card leaving the deck is a **chance node**
    instead: each card of the initial deal (seat by seat, slot by slot), the
    card drawn at the start of a turn, and a penalty card. At a chance node
    :attr:`is_chance_node` is true, :meth:`chance_outcomes` lists
    ``(rank, probability)`` over the ranks left in the draw pile, and
    :meth:`apply_chance` deals one. The draw pile is then a multiset, so
    reshuffling the discard pile needs no randomness. The default mode is
    unchanged.
    """

    def __init__(self, rules: RuleConfig | None = None, explicit_chance: bool = False) -> None:
        self.rules = rules if rules is not None else RuleConfig()
        self.layout = ActionLayout(self.rules.num_players, self.rules.max_slots)
        self.state: Optional[GameState] = None
        self._recent_events: list[PublicEvent] = []
        self.explicit_chance = bool(explicit_chance)
        # Explicit-chance mode: where the next chance card goes, or None:
        # ("deal", seat, slot) | ("draw",) | ("penalty", seat, slot).
        self._chance: Optional[tuple] = None

    def reset(self, seed: int | None = None) -> None:
        """Reset game to initial state with a reproducible seed."""
        rng = np.random.default_rng(seed)
        n = self.rules.num_players
        s = self.rules.max_slots
        init_s = self.rules.initial_slots
        explicit = self.explicit_chance
        if explicit:  # dealt one chance node at a time
            deck = [rank for rank in range(NUM_RANKS) for _ in range(COPIES_PER_RANK)]
        else:
            deck = create_deck(rng)

        grids = np.full((n, s), EMPTY, dtype=np.int8)
        if not explicit:
            for p in range(n):
                for slot in range(init_s):
                    grids[p, slot] = deck.pop()

        known = np.full((n, n, s), UNKNOWN, dtype=np.int8)
        peeked_by = np.zeros((n, s, n), dtype=bool)

        # Mark empty slots as EMPTY in known (the first init_s slots are dealt)
        for p in range(n):
            for slot in range(init_s, s):
                known[:, p, slot] = EMPTY

        if not explicit:
            self._initial_peeks(grids, known, peeked_by)

        discard_counts = np.zeros(NUM_RANKS, dtype=np.int8)

        self.state = GameState(
            grids=grids,
            known=known,
            peeked_by=peeked_by,
            draw_pile=deck,
            discard=[],
            discard_counts=discard_counts,
            phase=Phase.TURN_START,
            current=0,
            turn_actor=0,
            drawn=NONE_CARD,
            pending=None,
            last_discard=NONE_CARD,
            last_discarder=-1,
            stop_caller=None,
            turn=0,
            turns_left=None,
            react_queue=[],
            rng=rng,
        )
        self._recent_events = []
        self._chance = None
        if explicit:
            if init_s > 0:
                self._chance = ("deal", 0, 0)
            else:
                self._initial_peeks(grids, known, peeked_by)

    def _initial_peeks(self, grids: np.ndarray, known: np.ndarray, peeked_by: np.ndarray) -> None:
        # Initial peek at bottom 2 slots (slots 2 and 3 in standard 2x2 grid)
        init_s = self.rules.initial_slots
        peek_start = max(0, init_s - self.rules.initial_peeks)
        for p in range(self.rules.num_players):
            for slot in range(peek_start, init_s):
                card = grids[p, slot]
                known[p, p, slot] = card
                peeked_by[p, slot, p] = True

    # ------------------------------------------------- explicit chance

    @property
    def is_chance_node(self) -> bool:
        return self._chance is not None

    def chance_outcomes(self) -> list[tuple[int, float]]:
        """``(rank, probability)`` for each rank left in the draw pile."""
        if self._chance is None:
            raise RuntimeError("Not a chance node")
        pile = self.state.draw_pile
        counts = np.bincount(pile, minlength=NUM_RANKS)
        total = len(pile)
        return [(r, float(counts[r]) / total) for r in range(NUM_RANKS) if counts[r]]

    def apply_chance(self, rank: int) -> list[PublicEvent]:
        """Deal ``rank`` at the pending chance node; return the events it caused."""
        target = self._chance
        if target is None:
            raise RuntimeError("Not a chance node")
        st = self.state
        try:
            st.draw_pile.remove(int(rank))
        except ValueError:
            raise ValueError(f"Rank {rank} is not in the draw pile") from None
        card = np.int8(rank)
        self._chance = None
        events: list[PublicEvent] = []
        if target[0] == "deal":
            _, p, slot = target
            st.grids[p, slot] = card
            slot += 1
            if slot == self.rules.initial_slots:
                p, slot = p + 1, 0
            if p < self.rules.num_players:
                self._chance = ("deal", p, slot)
            else:
                self._initial_peeks(st.grids, st.known, st.peeked_by)
        elif target[0] == "draw":
            st.drawn = card
            st.phase = Phase.PLACE
        else:  # penalty
            _, p, slot = target
            self._deal_penalty(p, slot, card, events)
            self._advance_react(events)
        self._recent_events.extend(events)
        return events

    def _deal_penalty(
        self, p: int, slot: Optional[int], card: int, events: list[PublicEvent]
    ) -> None:
        """Give seat ``p`` a penalty card for a wrong match.

        With an empty slot the card goes there face down. With a full hand it is
        shown to everyone, its value is added to ``p``'s score, and it goes to
        the bottom of the discard pile (the card being matched stays on top).
        """
        st = self.state
        if slot is not None:
            st.grids[p, slot] = card
            st.known[:, p, slot] = UNKNOWN
            st.peeked_by[p, slot, :] = False
            events.append(PublicEvent("penalty_card", player=p, slot=slot))
            return
        st.penalty_points[p] += card_value(card)
        st.discard.insert(0, int(card))
        st.discard_counts[card] += 1
        events.append(PublicEvent("penalty_points", player=p, rank=int(card)))

    def _pile_has_cards(self) -> bool:
        """The reshuffle of :meth:`_draw_card`, for explicit chance (no shuffle needed)."""
        st = self.state
        if len(st.draw_pile) == 0 and len(st.discard) > 1:
            top_card = st.discard.pop()
            st.draw_pile = list(st.discard)
            st.discard = [top_card]
            st.discard_counts.fill(0)
            st.discard_counts[top_card] = 1
        return len(st.draw_pile) > 0

    @property
    def current_player(self) -> int:
        if self.state is None:
            raise RuntimeError("Game not initialized; call reset() first")
        return self.state.current

    @property
    def is_terminal(self) -> bool:
        if self.state is None:
            return False
        return self.state.phase == Phase.TERMINAL

    def legal_mask(self) -> np.ndarray:
        if self.state is None:
            raise RuntimeError("Game not initialized; call reset() first")
        return legal_mask(self.state, self.rules, self.layout)

    def _draw_card(self) -> int:
        st = self.state
        if len(st.draw_pile) == 0:
            # Reshuffle discard pile except top card
            if len(st.discard) > 1:
                top_card = st.discard.pop()
                st.draw_pile = list(st.discard)
                st.rng.shuffle(st.draw_pile)
                st.discard = [top_card]
                st.discard_counts.fill(0)
                st.discard_counts[top_card] = 1
            elif len(st.discard) == 1:
                return NONE_CARD
        if len(st.draw_pile) > 0:
            return st.draw_pile.pop()
        return NONE_CARD

    def step(self, action: int) -> StepResult:
        if self.state is None:
            raise RuntimeError("Game not initialized; call reset() first")
        if self.is_terminal:
            raise RuntimeError("Cannot step a terminal game")
        if self._chance is not None:
            raise RuntimeError("At a chance node; call apply_chance()")

        mask = self.legal_mask()
        if not mask[action]:
            raise ValueError(
                f"Illegal action {action} in phase {Phase(self.state.phase).name}"
            )

        events: list[PublicEvent] = []
        st = self.state
        curr = st.current

        if st.phase == Phase.TURN_START:
            if action == self.layout.encode_draw():
                if not (st.draw_pile or len(st.discard) > 1):
                    # Nothing to draw even after reshuffling the discard pile:
                    # the deck is exhausted and the game ends here, rather than
                    # handing out the NONE_CARD sentinel as if it were a card.
                    events.append(PublicEvent("deck_exhausted", player=curr))
                    st.phase = Phase.TERMINAL
                    events.append(PublicEvent("game_end", player=curr))
                elif not self.explicit_chance:
                    st.drawn = self._draw_card()
                    st.phase = Phase.PLACE
                    events.append(PublicEvent("draw", player=curr))
                else:
                    self._pile_has_cards()  # reshuffle if needed; apply_chance deals
                    self._chance = ("draw",)
                    events.append(PublicEvent("draw", player=curr))
            elif action == self.layout.encode_stop():
                st.stop_caller = curr
                # Every other player gets one more turn. _advance_turn counts
                # this (the caller's) turn too, so start one higher.
                st.turns_left = self.rules.num_players
                events.append(PublicEvent("stop_called", player=curr))
                self._advance_turn(events)

        elif st.phase == Phase.PLACE:
            if action == self.layout.encode_discard():
                discarded = st.drawn
                st.drawn = NONE_CARD
                st.discard.append(discarded)
                st.discard_counts[discarded] += 1
                st.last_discard = discarded
                st.last_discarder = curr
                events.append(PublicEvent("discard", player=curr, rank=discarded))

                power_phase = (
                    get_power_phase(discarded) if self.rules.powers_enabled else None
                )
                if power_phase is not None:
                    st.phase = power_phase
                    # A power with no legal targets (e.g. J/Q when the player
                    # or every opponent has an empty grid) is skipped so the
                    # acting player never faces an empty legal mask.
                    if not self.legal_mask().any():
                        self._finish_turn_action(events)
                else:
                    self._finish_turn_action(events)
            else:
                slot = action - self.layout.replace_off
                old_card = st.grids[curr, slot]
                new_card = st.drawn
                st.drawn = NONE_CARD
                st.grids[curr, slot] = new_card

                st.discard.append(old_card)
                st.discard_counts[old_card] += 1
                st.last_discard = old_card
                st.last_discarder = curr
                events.append(
                    PublicEvent("replace", player=curr, slot=slot, rank=old_card)
                )

                st.known[curr, curr, slot] = new_card
                for p in range(self.rules.num_players):
                    if p != curr:
                        st.known[p, curr, slot] = UNKNOWN
                st.peeked_by[curr, slot, :] = False
                st.peeked_by[curr, slot, curr] = True

                self._finish_turn_action(events)

        elif st.phase == Phase.POWER_PEEK_OWN:
            slot = action - self.layout.peek_own_off
            card = st.grids[curr, slot]
            st.known[curr, curr, slot] = card
            st.peeked_by[curr, slot, curr] = True
            events.append(PublicEvent("peek_own", player=curr, slot=slot))
            self._finish_turn_action(events)

        elif st.phase == Phase.POWER_PEEK_OTHER:
            rem = action - self.layout.peek_other_off
            rel_opp = rem // self.rules.max_slots
            slot = rem % self.rules.max_slots
            opp = (curr + 1 + rel_opp) % self.rules.num_players
            card = st.grids[opp, slot]
            st.known[curr, opp, slot] = card
            st.peeked_by[opp, slot, curr] = True
            events.append(
                PublicEvent("peek_other", player=curr, target_player=opp, slot=slot)
            )
            self._finish_turn_action(events)

        elif st.phase == Phase.POWER_SWAP_BLIND:
            _, dec = self.layout.decode_action(action)
            own_s = dec["own_slot"]
            rel_opp = dec["rel_opp"]
            opp_s = dec["opp_slot"]
            opp = (curr + 1 + rel_opp) % self.rules.num_players

            # Swap card values
            c1, c2 = st.grids[curr, own_s], st.grids[opp, opp_s]
            st.grids[curr, own_s], st.grids[opp, opp_s] = c2, c1

            # Swap knowledge across all viewers
            k1 = st.known[:, curr, own_s].copy()
            k2 = st.known[:, opp, opp_s].copy()
            st.known[:, curr, own_s] = k2
            st.known[:, opp, opp_s] = k1

            # Swap peeked_by
            pb1 = st.peeked_by[curr, own_s, :].copy()
            pb2 = st.peeked_by[opp, opp_s, :].copy()
            st.peeked_by[curr, own_s, :] = pb2
            st.peeked_by[opp, opp_s, :] = pb1

            events.append(
                PublicEvent(
                    "swap",
                    player=curr,
                    slot=own_s,
                    target_player=opp,
                    target_slot=opp_s,
                )
            )
            self._finish_turn_action(events)

        elif st.phase == Phase.POWER_Q_SELECT:
            _, dec = self.layout.decode_action(action)
            own_s = dec["own_slot"]
            rel_opp = dec["rel_opp"]
            opp_s = dec["opp_slot"]
            opp = (curr + 1 + rel_opp) % self.rules.num_players

            # Reveal both cards to current player
            st.known[curr, curr, own_s] = st.grids[curr, own_s]
            st.known[curr, opp, opp_s] = st.grids[opp, opp_s]
            st.peeked_by[curr, own_s, curr] = True
            st.peeked_by[opp, opp_s, curr] = True

            st.pending = (own_s, rel_opp, opp_s)
            st.phase = Phase.POWER_Q_DECIDE
            events.append(
                PublicEvent(
                    "q_select",
                    player=curr,
                    slot=own_s,
                    target_player=opp,
                    target_slot=opp_s,
                )
            )

        elif st.phase == Phase.POWER_Q_DECIDE:
            own_s, rel_opp, opp_s = st.pending
            opp = (curr + 1 + rel_opp) % self.rules.num_players
            st.pending = None

            if action == self.layout.encode_q_swap():
                c1, c2 = st.grids[curr, own_s], st.grids[opp, opp_s]
                st.grids[curr, own_s], st.grids[opp, opp_s] = c2, c1

                k1 = st.known[:, curr, own_s].copy()
                k2 = st.known[:, opp, opp_s].copy()
                st.known[:, curr, own_s] = k2
                st.known[:, opp, opp_s] = k1

                pb1 = st.peeked_by[curr, own_s, :].copy()
                pb2 = st.peeked_by[opp, opp_s, :].copy()
                st.peeked_by[curr, own_s, :] = pb2
                st.peeked_by[opp, opp_s, :] = pb1

                events.append(
                    PublicEvent(
                        "q_swap",
                        player=curr,
                        slot=own_s,
                        target_player=opp,
                        target_slot=opp_s,
                    )
                )
            else:
                events.append(PublicEvent("q_keep", player=curr))

            self._finish_turn_action(events)

        elif st.phase == Phase.REACT:
            if action == self.layout.encode_pass():
                events.append(PublicEvent("pass", player=curr))
                self._advance_react(events)
            else:
                slot = action - self.layout.match_off
                target = st.last_discard
                actual = st.grids[curr, slot]

                if actual == target:
                    # Match success: slot becomes empty
                    st.grids[curr, slot] = EMPTY
                    st.known[:, curr, slot] = EMPTY
                    st.peeked_by[curr, slot, :] = False
                    st.discard.append(actual)
                    st.discard_counts[actual] += 1
                    events.append(
                        PublicEvent(
                            "match_success", player=curr, slot=slot, rank=actual
                        )
                    )
                    st.react_queue.clear()
                    self._end_react(events)
                else:
                    # Wrong match
                    events.append(PublicEvent("match_fail", player=curr, slot=slot))
                    if self.rules.penalty_enabled:
                        penalty_slot = None
                        for s_idx in range(self.rules.max_slots):
                            if st.grids[curr, s_idx] == EMPTY:
                                penalty_slot = s_idx
                                break
                        if self.explicit_chance:
                            if self._pile_has_cards():
                                # apply_chance deals it and moves the reaction on
                                self._chance = ("penalty", curr, penalty_slot)
                                self._recent_events.extend(events)
                                return StepResult(events=events, done=False)
                            events.append(PublicEvent("penalty_skipped", player=curr))
                        else:
                            pen_card = self._draw_card()
                            if pen_card == NONE_CARD:
                                events.append(PublicEvent("penalty_skipped", player=curr))
                            else:
                                self._deal_penalty(curr, penalty_slot, pen_card, events)
                    self._advance_react(events)

        self._recent_events.extend(events)
        done = self.is_terminal
        ret = self.returns() if done else None
        return StepResult(events=events, done=done, returns=ret)

    def _finish_turn_action(self, events: list[PublicEvent]) -> None:
        st = self.state
        if self.rules.matching_enabled and st.last_discard != NONE_CARD:
            n = self.rules.num_players
            queue = []
            for i in range(n):
                p = (st.last_discarder + 1 + i) % n
                if p == st.last_discarder and not self.rules.match_self:
                    continue
                if not np.any(st.grids[p] != EMPTY):
                    continue
                if not self.rules.blind_match and not np.any(
                    st.known[p, p] == st.last_discard
                ):
                    continue
                queue.append(p)
            if queue:
                st.react_queue = queue
                st.current = st.react_queue.pop(0)
                st.phase = Phase.REACT
                return
        self._advance_turn(events)

    def _advance_react(self, events: list[PublicEvent]) -> None:
        st = self.state
        if st.react_queue:
            st.current = st.react_queue.pop(0)
            st.phase = Phase.REACT
        else:
            self._end_react(events)

    def _end_react(self, events: list[PublicEvent]) -> None:
        self._advance_turn(events)

    def _advance_turn(self, events: list[PublicEvent]) -> None:
        st = self.state
        if st.turns_left is not None:
            st.turns_left -= 1
            if st.turns_left <= 0:
                st.phase = Phase.TERMINAL
                events.append(PublicEvent("game_end", player=st.current))
                return

        st.turn += 1
        if st.turn >= self.rules.max_turns:
            st.phase = Phase.TERMINAL
            events.append(PublicEvent("game_end", player=st.current))
            return

        st.turn_actor = (st.turn_actor + 1) % self.rules.num_players
        st.current = st.turn_actor
        st.phase = Phase.TURN_START

    def returns(self) -> np.ndarray:
        """Compute final scores for all seats (sum of card values, lower is better)."""
        if self.state is None:
            raise RuntimeError("Game not initialized")
        scores = np.zeros(self.rules.num_players, dtype=np.float32)
        for p in range(self.rules.num_players):
            tot = 0
            for slot in range(self.rules.max_slots):
                card = self.state.grids[p, slot]
                tot += card_value(card)
            scores[p] = float(tot + int(self.state.penalty_points[p]))
        return scores

    def infoset(self, seat: int | None = None) -> InfoSet:
        """Generate InfoSet containing only legal knowledge for `seat` (defaults to current)."""
        if self.state is None:
            raise RuntimeError("Game not initialized")
        if seat is None:
            seat = self.state.current

        st = self.state
        n = self.rules.num_players
        s = self.rules.max_slots

        # Construct relative known grid [P_rel, S]
        rel_known = np.full((n, s), UNKNOWN, dtype=np.int8)
        for rel_p in range(n):
            abs_p = (seat + rel_p) % n
            rel_known[rel_p] = st.known[seat, abs_p]

        # Construct relative peeked_by [P_rel, S, P_rel_viewer]
        rel_peeked = np.zeros((n, s, n), dtype=bool)
        for rel_owner in range(n):
            abs_owner = (seat + rel_owner) % n
            for rel_viewer in range(n):
                abs_viewer = (seat + rel_viewer) % n
                rel_peeked[rel_owner, :, rel_viewer] = st.peeked_by[
                    abs_owner, :, abs_viewer
                ]

        discard_top = st.discard[-1] if len(st.discard) > 0 else NONE_CARD
        drawn = st.drawn if seat == st.current else NONE_CARD

        # Pending Q pair relative indices
        rel_pending = None
        if st.pending is not None and seat == st.current:
            own_s, rel_opp, opp_s = st.pending
            rel_pending = (own_s, rel_opp, opp_s)

        stop_caller_rel = None
        if st.stop_caller is not None:
            stop_caller_rel = (st.stop_caller - seat) % n

        return InfoSet(
            seat=seat,
            num_players=n,
            max_slots=s,
            phase=st.phase,
            drawn=drawn,
            discard_top=discard_top,
            known=rel_known,
            peeked_by=rel_peeked,
            discard_counts=st.discard_counts.copy(),
            draw_pile_size=len(st.draw_pile),
            pending=rel_pending,
            stop_caller=stop_caller_rel,
            turn=st.turn,
            turns_left=st.turns_left,
            recent_events=tuple(self._recent_events),
            penalty_points=np.roll(st.penalty_points, -seat).copy(),
        )

    def copy(self) -> Game:
        """Create a deep copy of the game state for rollouts / search."""
        if self.state is None:
            raise RuntimeError("Game not initialized")
        game_copy = Game(self.rules, self.explicit_chance)
        game_copy._chance = self._chance
        game_copy.state = self.state.copy()
        game_copy._recent_events = list(self._recent_events)
        return game_copy

    def __deepcopy__(self, memo: dict) -> Game:
        return self.copy()
