"""Any OpenSpiel game as a :class:`~tabletop_rl.core.game.Game` (``pip install open_spiel``).

``make("openspiel:leduc_poker")`` or ``OpenSpielGame("leduc_poker", players=3)``.
Observations are OpenSpiel's information-state tensor when the game has one,
otherwise its observation tensor. Only sequential (turn-based) games are supported.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from tabletop_rl.core.game import CHANCE, TERMINAL, Game, GameSpec
from tabletop_rl.core.spaces import Box


def _pyspiel():
    try:
        import pyspiel
    except ImportError as e:  # pragma: no cover
        raise ImportError("The OpenSpiel adapter needs `pip install open_spiel`.") from e
    return pyspiel


class OpenSpielGame(Game):
    def __init__(self, name: str, **params: Any) -> None:
        pyspiel = _pyspiel()
        self.spiel_name = name
        self.params = dict(params)
        self.sgame = pyspiel.load_game(name, self.params) if self.params else pyspiel.load_game(name)
        gt = self.sgame.get_type()
        if gt.dynamics != pyspiel.GameType.Dynamics.SEQUENTIAL:
            raise ValueError(f"{name} is not a sequential game")
        self._use_info = gt.provides_information_state_tensor
        if self._use_info:
            shape = tuple(self.sgame.information_state_tensor_shape())
        elif gt.provides_observation_tensor:
            shape = tuple(self.sgame.observation_tensor_shape())
        else:
            raise ValueError(f"{name} provides no observation tensor")
        missing = set()
        if not gt.provides_information_state_string:
            missing.add("infostate_key")
        self.missing_capabilities = missing
        perfect = gt.information == pyspiel.GameType.Information.PERFECT_INFORMATION
        self.spec = GameSpec(
            name=f"openspiel:{name}",
            num_players=self.sgame.num_players(),
            num_actions=self.sgame.num_distinct_actions(),
            obs_space=Box(shape),
            perfect_information=perfect,
            max_game_length=self.sgame.max_game_length(),
            params=self.params,
        )
        self.state = self.sgame.new_initial_state()
        self._rng = np.random.default_rng()

    def reset(self, seed: Optional[int] = None) -> None:
        self.state = self.sgame.new_initial_state()
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def current_player(self) -> int:
        if self.state.is_terminal():
            return TERMINAL
        if self.state.is_chance_node():
            return CHANCE
        return int(self.state.current_player())

    def legal_mask(self) -> np.ndarray:
        m = np.zeros(self.spec.num_actions, dtype=bool)
        if self.current_player() >= 0:
            m[self.state.legal_actions()] = True
        return m

    def step(self, action: int) -> None:
        self.state.apply_action(int(action))

    def is_terminal(self) -> bool:
        return bool(self.state.is_terminal())

    def returns(self) -> np.ndarray:
        return np.asarray(self.state.returns(), dtype=np.float32)

    def observation(self, player: int) -> np.ndarray:
        t = (self.state.information_state_tensor(player) if self._use_info
             else self.state.observation_tensor(player))
        return np.asarray(t, dtype=np.float32).reshape(self.spec.obs_space.shape)

    def clone(self) -> "OpenSpielGame":
        g = object.__new__(OpenSpielGame)
        g.__dict__.update(self.__dict__)
        g.state = self.state.clone()
        return g

    def chance_outcomes(self) -> list[tuple[int, float]]:
        return [(int(a), float(p)) for a, p in self.state.chance_outcomes()]

    def apply_chance(self, outcome: int) -> None:
        self.state.apply_action(int(outcome))

    def infostate_key(self, player: int) -> str:
        return self.state.information_state_string(player)

    def observation_text(self, player: int) -> str:
        try:
            return self.state.information_state_string(player)
        except Exception:
            return str(self.state)

    def action_name(self, action: int) -> str:
        p = self.state.current_player()
        return self.state.action_to_string(p, int(action))

    def determinize(self, player: int, rng: np.random.Generator) -> "OpenSpielGame":
        if self.spec.perfect_information:
            return self.clone()
        g = self.clone()
        g.state = self.state.resample_from_infostate(player, lambda: float(rng.random()))
        return g

