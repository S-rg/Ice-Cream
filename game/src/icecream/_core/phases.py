"""Turn state machine phases."""

from __future__ import annotations

from enum import IntEnum


class Phase(IntEnum):
    TURN_START = 0        # DRAW or STOP
    PLACE = 1             # DISCARD or REPLACE(s)
    POWER_PEEK_OWN = 2    # 7, 8 power: peek own slot
    POWER_PEEK_OTHER = 3  # 9, 10 power: peek opponent slot
    POWER_SWAP_BLIND = 4  # J power: blind swap pair
    POWER_Q_SELECT = 5    # Q power: select own & opponent card to peek
    POWER_Q_DECIDE = 6    # Q power: swap or keep
    REACT = 7             # matching reaction window
    TERMINAL = 8          # game finished


N_PHASES = len(Phase)
