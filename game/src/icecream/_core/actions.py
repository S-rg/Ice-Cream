"""Flat action space layout, encoding/decoding, and legal masking."""

from __future__ import annotations

import numpy as np
from icecream._core.cards import EMPTY
from icecream._core.config import RuleConfig
from icecream._core.phases import Phase
from icecream._core.state import GameState


class ActionLayout:
    """Manages the flat action space indexing for a given (N, S) configuration."""

    def __init__(self, num_players: int, max_slots: int) -> None:
        self.num_players = num_players
        self.max_slots = max_slots
        n, s = num_players, max_slots

        # Block offsets
        self.draw_off = 0
        self.stop_off = self.draw_off + 1
        self.discard_off = self.stop_off + 1
        self.replace_off = self.discard_off + 1
        self.peek_own_off = self.replace_off + s
        self.peek_other_off = self.peek_own_off + s
        self.swap_pair_off = self.peek_other_off + (n - 1) * s
        self.q_decide_off = self.swap_pair_off + s * (n - 1) * s
        self.pass_off = self.q_decide_off + 2
        self.match_off = self.pass_off + 1
        self.total_actions = self.match_off + s

    # Action encoders
    def encode_draw(self) -> int:
        return self.draw_off

    def encode_stop(self) -> int:
        return self.stop_off

    def encode_discard(self) -> int:
        return self.discard_off

    def encode_replace(self, slot: int) -> int:
        return self.replace_off + slot

    def encode_peek_own(self, slot: int) -> int:
        return self.peek_own_off + slot

    def encode_peek_other(self, rel_opp: int, slot: int) -> int:
        return self.peek_other_off + rel_opp * self.max_slots + slot

    def encode_swap_pair(self, own_slot: int, rel_opp: int, opp_slot: int) -> int:
        idx = (own_slot * (self.num_players - 1) + rel_opp) * self.max_slots + opp_slot
        return self.swap_pair_off + idx

    def encode_q_swap(self) -> int:
        return self.q_decide_off

    def encode_q_keep(self) -> int:
        return self.q_decide_off + 1

    def encode_pass(self) -> int:
        return self.pass_off

    def encode_match(self, slot: int) -> int:
        return self.match_off + slot

    # Action decoder
    def decode_action(self, action: int) -> tuple[str, dict]:
        if action == self.draw_off:
            return "DRAW", {}
        if action == self.stop_off:
            return "STOP", {}
        if action == self.discard_off:
            return "DISCARD", {}
        if self.replace_off <= action < self.replace_off + self.max_slots:
            return "REPLACE", {"slot": action - self.replace_off}
        if self.peek_own_off <= action < self.peek_own_off + self.max_slots:
            return "PEEK_OWN", {"slot": action - self.peek_own_off}
        if (
            self.peek_other_off
            <= action
            < self.peek_other_off + (self.num_players - 1) * self.max_slots
        ):
            rem = action - self.peek_other_off
            rel_opp = rem // self.max_slots
            slot = rem % self.max_slots
            return "PEEK_OTHER", {"rel_opp": rel_opp, "slot": slot}
        swap_size = self.max_slots * (self.num_players - 1) * self.max_slots
        if self.swap_pair_off <= action < self.swap_pair_off + swap_size:
            rem = action - self.swap_pair_off
            opp_slot = rem % self.max_slots
            rem2 = rem // self.max_slots
            rel_opp = rem2 % (self.num_players - 1)
            own_slot = rem2 // (self.num_players - 1)
            return "SWAP_PAIR", {
                "own_slot": own_slot,
                "rel_opp": rel_opp,
                "opp_slot": opp_slot,
            }
        if action == self.q_decide_off:
            return "Q_SWAP", {}
        if action == self.q_decide_off + 1:
            return "Q_KEEP", {}
        if action == self.pass_off:
            return "PASS", {}
        if self.match_off <= action < self.match_off + self.max_slots:
            return "MATCH", {"slot": action - self.match_off}
        raise ValueError(f"Action {action} out of range (total={self.total_actions})")


def legal_mask(state: GameState, rules: RuleConfig, layout: ActionLayout) -> np.ndarray:
    """Compute boolean legal action mask for current acting player."""
    mask = np.zeros(layout.total_actions, dtype=bool)
    phase = state.phase

    if phase == Phase.TERMINAL:
        return mask

    curr = state.current
    n = rules.num_players
    s = rules.max_slots

    if phase == Phase.TURN_START:
        mask[layout.encode_draw()] = True
        if rules.stop_enabled and state.stop_caller is None:
            mask[layout.encode_stop()] = True

    elif phase == Phase.PLACE:
        mask[layout.encode_discard()] = True
        for slot in range(s):
            if state.grids[curr, slot] != EMPTY:
                mask[layout.encode_replace(slot)] = True

    elif phase == Phase.POWER_PEEK_OWN:
        for slot in range(s):
            if state.grids[curr, slot] != EMPTY:
                mask[layout.encode_peek_own(slot)] = True

    elif phase == Phase.POWER_PEEK_OTHER:
        for o in range(n - 1):
            opp = (curr + 1 + o) % n
            for slot in range(s):
                if state.grids[opp, slot] != EMPTY:
                    mask[layout.encode_peek_other(o, slot)] = True

    elif phase in (Phase.POWER_SWAP_BLIND, Phase.POWER_Q_SELECT):
        for own_s in range(s):
            if state.grids[curr, own_s] == EMPTY:
                continue
            for o in range(n - 1):
                opp = (curr + 1 + o) % n
                for opp_s in range(s):
                    if state.grids[opp, opp_s] != EMPTY:
                        mask[layout.encode_swap_pair(own_s, o, opp_s)] = True

    elif phase == Phase.POWER_Q_DECIDE:
        mask[layout.encode_q_swap()] = True
        mask[layout.encode_q_keep()] = True

    elif phase == Phase.REACT:
        mask[layout.encode_pass()] = True
        for slot in range(s):
            if state.grids[curr, slot] == EMPTY:
                continue
            if rules.blind_match or state.known[curr, curr, slot] == state.last_discard:
                mask[layout.encode_match(slot)] = True

    return mask
