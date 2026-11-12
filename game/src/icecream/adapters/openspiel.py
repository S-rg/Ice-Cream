"""Ice Cream as an OpenSpiel (``pyspiel``) Python game.

Needs the optional extra: ``pip install -e "game[openspiel]"``. ``pyspiel`` is
imported only when a game is built, so importing this module is always safe.

    from icecream.adapters.openspiel import load_game
    game = load_game(RuleConfig(num_players=2, max_slots=1, initial_slots=1, max_turns=2))
    # or, once registered:  pyspiel.load_game("python_icecream(max_slots=1,...)")

The game runs the engine in explicit-chance mode (see :class:`icecream.Game`):
each card dealt or drawn is a chance node whose outcomes are the ranks left in
the draw pile, so OpenSpiel's exact algorithms (CFR, best response,
exploitability) can enumerate chance. Chance action ``r`` deals rank ``r``;
player actions are this library's action indices.

Utilities are terminal and zero-sum: ``(mean of the other seats' scores -
own score) / scale``, the reward the training library uses (``scale`` 10).

Information states. The **observation** of a player is a key of its
:class:`~icecream.InfoSet` (``key_fn``; by default a hash of every field but
the event log). The **information state** (perfect recall) is the player's
observation and action at each of its past decisions, then its current
observation. Algorithms that need perfect recall, such as best response and
exploitability, use ``information_state_string``. Passing
``information="observation"`` makes ``information_state_string`` return the
observation instead: an imperfect-recall abstraction under which a policy
needs nothing but the current observation, which is how this library's agents
and CFR tables play. Strings are prefixed with the player id, so the seats
never share an information state.

The full game is far too large to enumerate; exact methods are practical on
small variants, e.g. ``max_slots=1, initial_slots=1, max_turns=2`` without
powers, matching or penalties.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from icecream._core.actions import ActionLayout
from icecream._core.cards import NUM_RANKS, RANK_NAMES, VALUES
from icecream._core.config import RuleConfig
from icecream._core.engine import Game
from icecream.infoset import InfoSet

SHORT_NAME = "python_icecream"

_RULE_FIELDS = (
    "num_players", "max_slots", "initial_slots", "initial_peeks", "powers_enabled",
    "matching_enabled", "match_self", "penalty_enabled", "stop_enabled", "max_turns",
    "blind_match",
)


def observation_key(info: InfoSet) -> str:
    """A compact key of everything a player knows now, except the event log."""
    parts = (
        info.phase, info.drawn, info.discard_top, info.known.tobytes(), info.peeked_by.tobytes(),
        info.discard_counts.tobytes(), info.draw_pile_size, info.pending, info.stop_caller,
        info.turn, info.turns_left,
    )
    pen = info.penalty_points
    if pen is not None and pen.any():  # keys without penalties stay as before
        parts += (pen.tobytes(),)
    return hashlib.blake2b(repr(parts).encode(), digest_size=10).hexdigest()


def utilities(engine: Game, scale: float = 10.0) -> list[float]:
    """Zero-sum terminal utilities: (mean of the other seats' scores - own score) / scale."""
    scores = engine.returns().astype(np.float64)
    n, total = len(scores), scores.sum()
    return [float((total - sc) / (n - 1) - sc) / scale for sc in scores]


def _pyspiel():
    try:
        import pyspiel
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "The OpenSpiel adapter needs open_spiel: pip install -e \"game[openspiel]\""
        ) from e
    return pyspiel


def _game_type(pyspiel: Any) -> Any:
    defaults = RuleConfig()
    params = {f: getattr(defaults, f) for f in _RULE_FIELDS}
    params["scale"] = 10.0
    params["information"] = "perfect_recall"
    return pyspiel.GameType(
        short_name=SHORT_NAME,
        long_name="Ice Cream",
        dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
        chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
        information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
        utility=pyspiel.GameType.Utility.ZERO_SUM,
        reward_model=pyspiel.GameType.RewardModel.TERMINAL,
        max_num_players=4,
        min_num_players=2,
        provides_information_state_string=True,
        provides_information_state_tensor=False,
        provides_observation_string=True,
        provides_observation_tensor=False,
        parameter_specification=params,
    )


class _Shared:
    """Per-game settings shared by every state (deep copies are itself)."""

    def __init__(self, rules: RuleConfig, scale: float, key_fn: Callable[[InfoSet], str]) -> None:
        self.rules = rules
        self.scale = scale
        self.key_fn = key_fn

    def __deepcopy__(self, memo: Any) -> "_Shared":
        return self


_classes: Optional[tuple[type, type]] = None


def _build_classes() -> tuple[type, type]:
    """Define the pyspiel subclasses on first use (pyspiel is imported lazily)."""
    global _classes
    if _classes is not None:
        return _classes
    pyspiel = _pyspiel()
    game_type = _game_type(pyspiel)

    class IceCreamSpielGame(pyspiel.Game):
        """An OpenSpiel game over a :class:`RuleConfig`."""

        def __init__(self, params: Optional[dict] = None, key_fn: Optional[Callable] = None) -> None:
            params = dict(params or {})
            info_mode = params.pop("information", "perfect_recall")
            scale = float(params.pop("scale", 10.0))
            if info_mode not in ("perfect_recall", "observation"):
                raise ValueError(f"information must be perfect_recall or observation, got {info_mode!r}")
            rules = RuleConfig(**{k: params[k] for k in _RULE_FIELDS if k in params})
            n, s = rules.num_players, rules.max_slots
            spread = float(VALUES.max() - VALUES.min()) * s / scale
            max_len = n * rules.initial_slots + rules.max_turns * (4 + 2 * n) + 2 * n
            info = pyspiel.GameInfo(
                num_distinct_actions=ActionLayout(n, s).total_actions,
                max_chance_outcomes=NUM_RANKS,
                num_players=n,
                min_utility=-spread,
                max_utility=spread,
                utility_sum=0.0,
                max_game_length=max_len,
            )
            full = {f: getattr(rules, f) for f in _RULE_FIELDS}
            full.update(scale=scale, information=info_mode)
            super().__init__(game_type, info, full)
            self.rules = rules
            self.information = info_mode
            self._shared = _Shared(rules, scale, key_fn or observation_key)

        def new_initial_state(self) -> "IceCreamSpielState":
            return IceCreamSpielState(self)

        def make_py_observer(self, iig_obs_type: Any = None, params: Any = None) -> "_Observer":
            if params:
                raise ValueError(f"Observation parameters not supported; passed {params}")
            perfect = iig_obs_type is None or iig_obs_type.perfect_recall
            return _Observer(perfect and self.information == "perfect_recall")

    class IceCreamSpielState(pyspiel.State):
        def __init__(self, game: IceCreamSpielGame) -> None:
            super().__init__(game)
            # pyspiel's child() deep-copies __dict__, so the game's settings ride
            # in a holder that deep-copies to itself, and Game deep-copies with copy().
            self._g = game._shared
            self.engine = Game(game.rules, explicit_chance=True)
            self.engine.reset(0)
            self.past: list[list[str]] = [[] for _ in range(game.rules.num_players)]
            self._keys: dict[int, str] = {}

        # ------------------------------------------------------ pyspiel API

        def current_player(self) -> int:
            if self.engine.is_terminal:
                return pyspiel.PlayerId.TERMINAL
            if self.engine.is_chance_node:
                return pyspiel.PlayerId.CHANCE
            return self.engine.current_player

        def _legal_actions(self, player: int) -> list[int]:
            return np.flatnonzero(self.engine.legal_mask()).tolist()

        def chance_outcomes(self) -> list[tuple[int, float]]:
            return self.engine.chance_outcomes()

        def _apply_action(self, action: int) -> None:
            if self.engine.is_chance_node:
                self.engine.apply_chance(action)
            else:
                p = self.engine.current_player
                self.past[p].append(f"{self.observation_key(p)}>{action}")
                self.engine.step(action)
            self._keys = {}

        def _action_to_string(self, player: int, action: int) -> str:
            if player == pyspiel.PlayerId.CHANCE:
                return f"deal:{RANK_NAMES[action]}"
            kind, args = self.engine.layout.decode_action(action)
            return kind + "".join(f",{k}={v}" for k, v in sorted(args.items()))

        def is_terminal(self) -> bool:
            return self.engine.is_terminal

        def returns(self) -> list[float]:
            n = self._g.rules.num_players
            if not self.engine.is_terminal:
                return [0.0] * n
            return utilities(self.engine, self._g.scale)

        def __str__(self) -> str:
            st = self.engine.state
            return f"grids={st.grids.tolist()} phase={st.phase} turn={st.turn} pile={len(st.draw_pile)}"

        # ------------------------------------------------------ keys

        def infoset(self, player: int) -> InfoSet:
            return self.engine.infoset(player)

        def observation_key(self, player: int) -> str:
            key = self._keys.get(player)
            if key is None:
                key = self._keys[player] = self._g.key_fn(self.engine.infoset(player))
            return key

        def information_key(self, player: int, perfect_recall: bool) -> str:
            now = self.observation_key(player)
            if not perfect_recall:
                return f"{player}:{now}"
            return f"{player}:" + ";".join([*self.past[player], now])

    class _Observer:
        """String-only observer (no tensors), conforming to pyspiel's PyObserver."""

        def __init__(self, perfect_recall: bool) -> None:
            self.perfect_recall = perfect_recall
            self.tensor = np.zeros(0, np.float32)
            self.dict: dict[str, np.ndarray] = {}

        def set_from(self, state: Any, player: int) -> None:
            pass

        def string_from(self, state: Any, player: int) -> str:
            return state.information_key(player, self.perfect_recall)

    pyspiel.register_game(game_type, IceCreamSpielGame)
    _classes = (IceCreamSpielGame, IceCreamSpielState)
    return _classes


def load_game(
    rules: Optional[RuleConfig] = None,
    information: str = "perfect_recall",
    key_fn: Optional[Callable[[InfoSet], str]] = None,
    scale: float = 10.0,
) -> Any:
    """Build the OpenSpiel game for ``rules``.

    ``key_fn`` maps an :class:`InfoSet` to the observation key (default
    :func:`observation_key`); the training library passes its ``infoset_key``
    so OpenSpiel tables line up with its own CFR tables.
    """
    game_cls, _ = _build_classes()
    rules = rules if rules is not None else RuleConfig()
    params: dict[str, Any] = {f: getattr(rules, f) for f in _RULE_FIELDS}
    params.update(information=information, scale=float(scale))
    return game_cls(params, key_fn=key_fn)


def register() -> None:
    """Register ``python_icecream`` with pyspiel, so ``pyspiel.load_game`` finds it."""
    _build_classes()


# ---------------------------------------------------------------- compiling


class TreeTooLarge(RuntimeError):
    pass


@dataclass
class SpielInfoset:
    """One information state of a compiled game."""

    player: int
    key: str  # the observation key at this information state
    info: InfoSet  # a representative InfoSet (the first one met)
    actions: np.ndarray  # this library's legal actions, ascending
    efg_actions: list[int]  # the compiled game's ids for the same actions


@dataclass
class CompiledGame:
    """The whole game tree as an OpenSpiel C++ ``efg_game``.

    OpenSpiel's C++ algorithms (CFR, CFR+, best response, NashConv) run on it
    at C++ speed; ``infosets`` maps its information-state strings back to
    this library's keys, InfoSets and actions.
    """

    game: Any
    infosets: dict[str, SpielInfoset]
    rules: RuleConfig
    information: str
    num_nodes: int

    def tabular_policy(self, probs_of: Callable[[SpielInfoset], np.ndarray]) -> Any:
        """A ``pyspiel.TabularPolicy`` from full-size action probabilities per infoset."""
        pyspiel = _pyspiel()
        table = {}
        for name, entry in self.infosets.items():
            p = np.asarray(probs_of(entry), dtype=np.float64)[entry.actions]
            p = p / p.sum() if p.sum() > 0 else np.full(len(p), 1.0 / len(p))
            table[name] = list(zip(entry.efg_actions, p.tolist()))
        return pyspiel.TabularPolicy(table)


def compile_game(
    rules: RuleConfig,
    information: str = "perfect_recall",
    key_fn: Optional[Callable[[InfoSet], str]] = None,
    scale: float = 10.0,
    max_nodes: int = 2_000_000,
) -> CompiledGame:
    """Enumerate the game tree once and load it as an OpenSpiel ``efg_game``.

    ``information`` is ``"perfect_recall"`` (an information state is the
    player's past observations and actions plus the current observation) or
    ``"observation"`` (the current observation only, an imperfect-recall
    abstraction). Raises :class:`TreeTooLarge` beyond ``max_nodes`` nodes.
    """
    if information not in ("perfect_recall", "observation"):
        raise ValueError(f"information must be perfect_recall or observation, got {information!r}")
    pyspiel = _pyspiel()
    key_fn = key_fn or observation_key
    n = rules.num_players
    lines: list[str] = []
    infoset_num: list[dict[str, int]] = [{} for _ in range(n)]
    infosets: dict[str, SpielInfoset] = {}
    label_ids: dict[str, int] = {}  # efg_game numbers player actions by first appearance
    counters = {"nodes": 0, "chance": 0, "terminal": 0}

    def visit(g: Game, past: tuple[list[str], ...]) -> None:
        counters["nodes"] += 1
        if counters["nodes"] > max_nodes:
            raise TreeTooLarge(
                f"The game tree has more than {max_nodes:,} nodes; exact methods need tiny "
                "rule variants (e.g. max_slots: 1, initial_slots: 1, max_turns: 1 or 2)."
            )
        if g.is_terminal:
            counters["terminal"] += 1
            pay = " ".join(repr(u) for u in utilities(g, scale))
            lines.append(f't "" {counters["terminal"]} "" {{ {pay} }}')
            return
        if g.is_chance_node:
            counters["chance"] += 1
            outcomes = g.chance_outcomes()
            body = " ".join(f'"r{r}" {p!r}' for r, p in outcomes)
            lines.append(f'c "" {counters["chance"]} "" {{ {body} }} 0')
            for r, _ in outcomes:
                c = g.copy()
                c.apply_chance(r)
                visit(c, past)
            return
        p = g.current_player
        info = g.infoset(p)
        key = str(key_fn(info)).replace('"', "'")
        ident = key if information == "observation" else ";".join([*past[p], key])
        num = infoset_num[p].get(ident)
        legal = np.flatnonzero(g.legal_mask())
        labels = [f"a{a}" for a in legal]
        for lbl in labels:
            label_ids.setdefault(lbl, len(label_ids))
        if num is None:
            num = infoset_num[p][ident] = len(infoset_num[p]) + 1
            infosets[f"{p}-{p}-{num}-{key}"] = SpielInfoset(
                p, key, info, legal, [label_ids[lbl] for lbl in labels])
        body = " ".join(f'"{lbl}"' for lbl in labels)
        lines.append(f'p "" {p + 1} {num} "{key}" {{ {body} }} 0')
        for a in legal:
            c = g.copy()
            c.step(int(a))
            if information == "observation":
                visit(c, past)
            else:
                nxt = list(past)
                nxt[p] = [*past[p], f"{key}>{a}"]
                visit(c, tuple(nxt))

    root = Game(rules, explicit_chance=True)
    root.reset(0)
    visit(root, tuple([] for _ in range(n)))
    players = " ".join(f'"P{i}"' for i in range(n))
    efg = f'EFG 2 R "icecream {rules.rule_hash()}" {{ {players} }}\n' + "\n".join(lines) + "\n"
    game = pyspiel.load_efg_game(efg)
    return CompiledGame(game, infosets, rules, information, counters["nodes"])
