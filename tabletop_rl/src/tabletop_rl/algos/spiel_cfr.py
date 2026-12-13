"""Full-width CFR, CFR+ and Discounted CFR, run by OpenSpiel's own solvers.

Needs ``open_spiel`` (``pip install "tabletop-rl[openspiel]"``).

Registered as ``spiel_cfr``, ``spiel_cfr_plus`` and ``spiel_dcfr``. Each wraps
OpenSpiel's ``open_spiel.python.algorithms.cfr.CFRSolver`` / ``CFRPlusSolver``
and ``discounted_cfr.DCFRSolver`` unchanged. The game (any game with ``clone``,
``infostate_key`` and explicit chance, or no chance) is enumerated once and
loaded into OpenSpiel as an extensive-form (EFG) game, so an iteration is an
exact full-width pass with no sampling. The native ``cfr``/``cfr_plus``/``dcfr``
trainers do the same in Python; these are a reference implementation and are
faster on larger trees.

Information sets are the game's ``infostate_key``, so the average policy is an
ordinary table: it plays through the table agent, loads from checkpoints and sits
at league tables. ``nash_conv_every`` adds the exact NashConv (see
:mod:`tabletop_rl.arena.exploitability`) to the metrics.

Work is counted as tree nodes per iteration times the number of players
(OpenSpiel's solvers make one pass per player), so league budgets compare with
other learners' engine steps.

References: Zinkevich et al., "Regret Minimization in Games with Incomplete
Information", NeurIPS 2007; Tammelin, "Solving Large Imperfect Information
Games Using CFR+", 2014; Brown & Sandholm, "Solving Imperfect-Information
Games via Discounted Regret Minimization", AAAI 2019.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import numpy as np

from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.algos.tree_base import ITERATION_DONE, TraversalBudgetExceeded, TreeLearner
from tabletop_rl.core.game import CHANCE, Game


@dataclass
class CompiledGame:
    """A game enumerated into an OpenSpiel EFG game."""

    game: Any  # pyspiel.Game
    num_nodes: int
    infosets: dict[str, tuple[str, dict[int, int]]] = field(default_factory=dict)
    """OpenSpiel information state string -> (our infostate key, {OpenSpiel action id: our action})."""


def _q(s: str) -> str:
    return s.replace("\\", "/").replace('"', "'")


def compile_game(make_game, max_nodes: int = 2_000_000) -> CompiledGame:
    """Enumerate ``make_game()`` (reset with seed 0) into an OpenSpiel EFG game."""
    import pyspiel

    root = make_game()
    root.reset(0)
    n = root.spec.num_players
    lines: list[str] = []
    numbers: list[dict[str, int]] = [{} for _ in range(n)]
    keys: dict[tuple[int, int], str] = {}
    counter = {"nodes": 0, "chance": 0, "outcome": 0}

    def walk(g: Game, depth: int) -> None:
        counter["nodes"] += 1
        if counter["nodes"] > max_nodes:
            raise TraversalBudgetExceeded(f"the game tree has more than {max_nodes:,} nodes")
        pad = "  " * depth
        if g.is_terminal():
            counter["outcome"] += 1
            pay = " ".join(repr(float(x)) for x in g.returns())
            lines.append(f'{pad}t "" {counter["outcome"]} "" {{ {pay} }}')
            return
        cur = g.current_player()
        if cur == CHANCE:
            counter["chance"] += 1
            outs = g.chance_outcomes()
            body = " ".join(f'"o{o}" {float(p)!r}' for o, p in outs)
            lines.append(f'{pad}c "" {counter["chance"]} "" {{ {body} }} 0')
            for o, _ in outs:
                c = g.clone()
                c.apply_chance(o)
                walk(c, depth + 1)
            return
        key = g.infostate_key(cur)
        legal = np.flatnonzero(g.legal_mask())
        num = numbers[cur].setdefault(key, len(numbers[cur]) + 1)
        keys.setdefault((cur, num), key)
        acts = " ".join(f'"a{int(a)}"' for a in legal)
        lines.append(f'{pad}p "" {cur + 1} {num} "{_q(key)}" {{ {acts} }} 0')
        for a in legal:
            c = g.clone()
            c.step(int(a))
            walk(c, depth + 1)

    walk(root, 0)
    players = " ".join(f'"P{i}"' for i in range(n))
    text = f'EFG 2 R "{_q(root.spec.name)}" {{ {players} }}\n""\n\n' + "\n".join(lines) + "\n"
    game = pyspiel.load_efg_game(text)
    # EFG action ids are global per action label: map them back through the labels ("a<our action>").
    infosets: dict[str, tuple[str, dict[int, int]]] = {}
    stack = [game.new_initial_state()]
    while stack:
        st = stack.pop()
        if st.is_terminal():
            continue
        if not st.is_chance_node():
            name = st.information_state_string()
            if name not in infosets:
                p, _, num = name.split("-", 3)[:3]
                infosets[name] = (keys[(int(p), int(num))],
                                  {a: int(st.action_to_string(a)[1:]) for a in st.legal_actions()})
        stack.extend(st.child(a) for a in st.legal_actions())
    return CompiledGame(game, counter["nodes"], infosets)


class SpielCFRTrainerBase(TreeLearner):
    def __init__(self, make_game, max_nodes: int = 2_000_000, nash_conv_every: int = 10, **kw: Any) -> None:
        super().__init__(make_game, **kw)
        self.max_tree = int(max_nodes)
        self.nash_conv_every = int(nash_conv_every)
        self.last_nash_conv: Optional[float] = None
        self._compiled: Optional[CompiledGame] = None
        self._solver: Any = None
        self._avg: Optional[dict[str, np.ndarray]] = None

    def _make_solver(self, game: Any) -> Any:
        raise NotImplementedError

    @property
    def compiled(self) -> CompiledGame:
        if self._compiled is None:
            try:
                self._compiled = compile_game(self.make_game, self.max_tree)
            except TraversalBudgetExceeded as e:
                raise TraversalBudgetExceeded(f"{self.algo_name}: {e}") from None
        return self._compiled

    @property
    def solver(self) -> Any:
        if self._solver is None:
            self._solver = self._make_solver(self.compiled.game)
        return self._solver

    def _work(self) -> Iterator[Any]:
        while True:
            self.solver.evaluate_and_update_policy()
            self.iteration += 1
            self._avg = None
            steps = self.compiled.num_nodes * self.num_players
            self.total_steps += steps
            if self.nash_conv_every and self.iteration % self.nash_conv_every == 0:
                from tabletop_rl.arena.exploitability import nash_conv

                self.last_nash_conv = nash_conv(self.make_game, self.average_policy())
            yield steps
            yield ITERATION_DONE

    def metrics(self) -> dict[str, float]:
        out = super().metrics()
        if self._compiled is not None:
            out["infosets"] = float(len(self._compiled.infosets))
        if self.last_nash_conv is not None:
            out["nash_conv"] = self.last_nash_conv
        return out

    def average_policy(self) -> dict[str, np.ndarray]:
        if self._solver is None:
            return {}
        if self._avg is None:
            pol = self.solver.average_policy()
            out: dict[str, np.ndarray] = {}
            for name, idx in pol.state_lookup.items():
                key, actions = self.compiled.infosets[name]
                full = np.zeros(self.num_actions)
                row = pol.action_probability_array[idx]
                for sa, ours in actions.items():
                    full[ours] = row[sa]
                out[key] = full / full.sum() if full.sum() > 0 else full
            self._avg = out
        return self._avg

    def trainer_state(self) -> dict[str, Any]:
        s = self.solver
        return {**super().trainer_state(), "solver_iteration": int(s._iteration),
                "nodes": {name: ({int(a): float(v) for a, v in node.cumulative_regret.items()},
                                 {int(a): float(v) for a, v in node.cumulative_policy.items()})
                          for name, node in s._info_state_nodes.items()},
                "last_nash_conv": self.last_nash_conv}

    def load_trainer_state(self, state, policies) -> None:
        from open_spiel.python.algorithms import cfr

        super().load_trainer_state(state, policies)
        s = self.solver
        s._iteration = int(state.get("solver_iteration", 0))
        for name, (regret, policy) in state.get("nodes", {}).items():
            node = s._info_state_nodes[name]
            node.cumulative_regret.clear()
            node.cumulative_regret.update(regret)
            node.cumulative_policy.clear()
            node.cumulative_policy.update(policy)
        cfr._update_current_policy(s._current_policy, s._info_state_nodes)
        self.last_nash_conv = state.get("last_nash_conv")
        self._avg = None


@register_trainer("spiel_cfr")
class SpielCFRTrainer(SpielCFRTrainerBase):
    """Vanilla CFR (alternating updates), OpenSpiel's ``CFRSolver``."""

    algo_name = "spiel_cfr"

    def _make_solver(self, game: Any) -> Any:
        from open_spiel.python.algorithms import cfr

        return cfr.CFRSolver(game)


@register_trainer("spiel_cfr_plus")
class SpielCFRPlusTrainer(SpielCFRTrainerBase):
    """CFR+ (regret matching+, linear averaging), OpenSpiel's ``CFRPlusSolver``."""

    algo_name = "spiel_cfr_plus"

    def _make_solver(self, game: Any) -> Any:
        from open_spiel.python.algorithms import cfr

        return cfr.CFRPlusSolver(game)


@register_trainer("spiel_dcfr")
class SpielDCFRTrainer(SpielCFRTrainerBase):
    """Discounted CFR, OpenSpiel's ``DCFRSolver`` (defaults alpha 1.5, beta 0, gamma 2)."""

    algo_name = "spiel_dcfr"

    def __init__(self, make_game, alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0, **kw: Any) -> None:
        super().__init__(make_game, **kw)
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)

    def hparams(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "beta": self.beta, "gamma": self.gamma}

    def _make_solver(self, game: Any) -> Any:
        from open_spiel.python.algorithms import discounted_cfr

        return discounted_cfr.DCFRSolver(game, alpha=self.alpha, beta=self.beta, gamma=self.gamma)
