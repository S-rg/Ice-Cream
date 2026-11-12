"""Player protocol, RandomPlayer, and HeuristicPlayer baseline bots."""

from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np

from icecream._core.actions import ActionLayout
from icecream._core.cards import (
    EMPTY,
    NONE_CARD,
    RANK_7,
    RANK_8,
    RANK_9,
    RANK_10,
    RANK_J,
    RANK_Q,
    UNKNOWN,
    card_value,
)
from icecream._core.config import RuleConfig
from icecream._core.events import PublicEvent
from icecream._core.phases import Phase
from icecream.infoset import InfoSet


@runtime_checkable
class Player(Protocol):
    """Minimal player protocol for game execution, referee, and CLI."""

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        """Called at start of game."""
        ...

    def act(self, infoset: InfoSet, mask: np.ndarray) -> int:
        """Select a legal flat action given current InfoSet and legal mask."""
        ...

    def observe(self, event: PublicEvent) -> None:
        """Optional: observe public game events."""
        ...


class RandomPlayer:
    """Agent that chooses uniformly at random among all legal actions."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, infoset: InfoSet, mask: np.ndarray) -> int:
        legal_indices = np.flatnonzero(mask)
        if len(legal_indices) == 0:
            raise RuntimeError("No legal actions available")
        return int(self.rng.choice(legal_indices))

    def observe(self, event: PublicEvent) -> None:
        pass


class HeuristicPlayer:
    """Competent rule-based bot utilizing basic card values and power logic."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.seat: int = 0
        self.rules: RuleConfig = RuleConfig()
        self.layout: ActionLayout = ActionLayout(2, 4)

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        self.seat = seat
        self.rules = rules
        self.layout = ActionLayout(rules.num_players, rules.max_slots)
        self.rng = np.random.default_rng(seed)

    def observe(self, event: PublicEvent) -> None:
        pass

    def act(self, infoset: InfoSet, mask: np.ndarray) -> int:
        phase = infoset.phase
        layout = self.layout
        s_count = self.rules.max_slots

        # 1. TURN_START
        if phase == Phase.TURN_START:
            # Consider STOP if known score is low and we're in the lead
            if mask[layout.encode_stop()]:
                my_exp = infoset.expected_score(0)
                opp_exp = min(
                    infoset.expected_score(o) for o in range(1, self.rules.num_players)
                )
                if my_exp <= 7.0 and my_exp < opp_exp:
                    return layout.encode_stop()
            return layout.encode_draw()

        # 2. PLACE
        elif phase == Phase.PLACE:
            drawn_rank = infoset.drawn
            drawn_val = card_value(drawn_rank)

            # Find own slot with maximum card value
            worst_slot = -1
            worst_val = -999
            for s in range(s_count):
                if not mask[layout.encode_replace(s)]:
                    continue
                k = infoset.known[0, s]
                val = card_value(k) if k != UNKNOWN else infoset.expected_rank_value()
                if val > worst_val:
                    worst_val = val
                    worst_slot = s

            # Kings (value -1) should ALWAYS replace the worst slot!
            if drawn_val == -1 and worst_slot != -1:
                return layout.encode_replace(worst_slot)

            # If drawn card is better than our worst known/believed slot
            if worst_slot != -1 and drawn_val < worst_val - 1.5:
                return layout.encode_replace(worst_slot)

            # If drawn card is a power card and powers enabled, discarding activates it
            if self.rules.powers_enabled and drawn_rank in (
                RANK_7,
                RANK_8,
                RANK_9,
                RANK_10,
                RANK_J,
                RANK_Q,
            ):
                return layout.encode_discard()

            # Otherwise if drawn card is moderately low (<= 4) and we have unknown slots
            for s in range(s_count):
                if (
                    mask[layout.encode_replace(s)]
                    and infoset.known[0, s] == UNKNOWN
                    and drawn_val <= 4
                ):
                    return layout.encode_replace(s)

            return layout.encode_discard()

        # 3. POWER_PEEK_OWN
        elif phase == Phase.POWER_PEEK_OWN:
            # Peek an unknown own slot if possible
            for s in range(s_count):
                if mask[layout.encode_peek_own(s)] and infoset.known[0, s] == UNKNOWN:
                    return layout.encode_peek_own(s)
            legal = np.flatnonzero(mask)
            return int(self.rng.choice(legal))

        # 4. POWER_PEEK_OTHER
        elif phase == Phase.POWER_PEEK_OTHER:
            # Peek an unknown opponent slot
            for o in range(self.rules.num_players - 1):
                opp = o + 1
                for s in range(s_count):
                    act = layout.encode_peek_other(o, s)
                    if mask[act] and infoset.known[opp, s] == UNKNOWN:
                        return act
            legal = np.flatnonzero(mask)
            return int(self.rng.choice(legal))

        # 5. POWER_SWAP_BLIND
        elif phase == Phase.POWER_SWAP_BLIND:
            # Swap own worst card for opponent's unknown card
            worst_own_s = 0
            worst_own_val = -999
            for s in range(s_count):
                k = infoset.known[0, s]
                if k == EMPTY:
                    continue  # nothing to swap away
                val = card_value(k) if k != UNKNOWN else 6.0
                if val > worst_own_val:
                    worst_own_val = val
                    worst_own_s = s

            # Find opponent unknown slot
            best_act = None
            for o in range(self.rules.num_players - 1):
                opp = o + 1
                for opp_s in range(s_count):
                    act = layout.encode_swap_pair(worst_own_s, o, opp_s)
                    if mask[act]:
                        best_act = act
                        if infoset.known[opp, opp_s] == UNKNOWN:
                            return act
            if best_act is not None:
                return best_act
            legal = np.flatnonzero(mask)
            return int(self.rng.choice(legal))

        # 6. POWER_Q_SELECT
        elif phase == Phase.POWER_Q_SELECT:
            # Pick own worst card and opponent unknown slot
            worst_own_s = 0
            worst_own_val = -999
            for s in range(s_count):
                k = infoset.known[0, s]
                if k == EMPTY:
                    continue  # nothing to swap away
                val = card_value(k) if k != UNKNOWN else 6.0
                if val > worst_own_val:
                    worst_own_val = val
                    worst_own_s = s

            for o in range(self.rules.num_players - 1):
                for opp_s in range(s_count):
                    act = layout.encode_swap_pair(worst_own_s, o, opp_s)
                    if mask[act]:
                        return act
            legal = np.flatnonzero(mask)
            return int(self.rng.choice(legal))

        # 7. POWER_Q_DECIDE
        elif phase == Phase.POWER_Q_DECIDE:
            if infoset.pending is not None:
                own_s, rel_opp, opp_s = infoset.pending
                own_card = infoset.known[0, own_s]
                opp_card = infoset.known[rel_opp + 1, opp_s]
                # Swap if own card is worse than opponent card
                if card_value(own_card) > card_value(opp_card):
                    return layout.encode_q_swap()
            return layout.encode_q_keep()

        # 8. REACT
        elif phase == Phase.REACT:
            target = infoset.discard_top
            if target != NONE_CARD:
                # If we definitely know we have the matching card, match it!
                for s in range(s_count):
                    if mask[layout.encode_match(s)] and infoset.known[0, s] == target:
                        return layout.encode_match(s)
            return layout.encode_pass()

        # Fallback to random legal
        legal = np.flatnonzero(mask)
        return int(self.rng.choice(legal))
