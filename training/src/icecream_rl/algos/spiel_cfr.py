"""Full-width CFR, CFR+ and Discounted CFR, run by OpenSpiel's own solvers.

Needs ``open_spiel`` (``pip install -e "game[openspiel]"``).

Registered as ``cfr_full``, ``cfr_plus`` and ``dcfr``. Each wraps OpenSpiel's
``open_spiel.python.algorithms.cfr.CFRSolver`` / ``CFRPlusSolver`` and
``discounted_cfr.DCFRSolver`` unchanged. The game is enumerated once with
explicit chance (every deal and draw is a chance node, weighted by the cards
left) and loaded as an OpenSpiel C++ game (see
``icecream.adapters.openspiel.compile_game``), so an iteration is an exact
full-width pass over every deal: no sampling at all, unlike ``cfr`` (one deal
per iteration) and the Monte Carlo variants.

Information states are this library's ``infoset_key`` (the current flat
observation), the same abstraction as ``cfr`` and the MCCFR trainers, so the
average policy is an ordinary CFR table: it plays through ``CFRPolicyAgent``,
loads with ``ckpt:``, and sits at league tables. ``nash_conv_every`` reports
the table's exact NashConv against perfect-recall best responses (see
``icecream_rl.arena.exploitability``) in the metrics.

Work is counted as tree nodes per iteration times the number of players
(OpenSpiel's solvers make one alternating pass per player), so league budgets
compare with other learners' engine steps.

Only tiny rule variants are feasible: ``exact_cfr_micro.yaml`` (16k nodes) runs
an iteration in about a quarter of a second; one slot with two turns (190k
nodes) in a few seconds. Bigger trees stop with a clear error at
``max_nodes``.

References: Zinkevich et al., "Regret Minimization in Games with Incomplete
Information", NeurIPS 2007; Tammelin, "Solving Large Imperfect Information
Games Using CFR+", 2014; Brown & Sandholm, "Solving Imperfect-Information
Games via Discounted Regret Minimization", AAAI 2019.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional

import numpy as np

from icecream import RuleConfig
from icecream_rl.agents.tabular import CFRPolicyAgent, infoset_key
from icecream_rl.algos.registry import register_trainer
from icecream_rl.algos.tree_base import ITERATION_DONE, TraversalBudgetExceeded, TreeTrainerBase


class SpielCFRTrainerBase(TreeTrainerBase):
    uses_model = False

    def __init__(
        self,
        model: Any = None,
        rules: Optional[RuleConfig] = None,
        max_nodes: int = 2_000_000,
        nash_conv_every: int = 10,
        seed: Optional[int] = None,
        device: str = "cpu",
        max_total_steps: int = 0,
    ) -> None:
        super().__init__(rules, seed, device, max_nodes)
        self.nash_conv_every = int(nash_conv_every)
        self.last_nash_conv: Optional[float] = None
        self._compiled: Any = None
        self._solver: Any = None
        self._avg: Optional[dict[str, np.ndarray]] = None

    def _make_solver(self, game: Any) -> Any:
        raise NotImplementedError

    @property
    def compiled(self) -> Any:
        if self._compiled is None:
            from icecream.adapters.openspiel import TreeTooLarge, compile_game

            try:
                self._compiled = compile_game(self.rules, information="observation",
                                              key_fn=infoset_key, max_nodes=self.max_nodes)
            except TreeTooLarge as e:
                raise TraversalBudgetExceeded(f"{self.algo_name}: {e}") from None
        return self._compiled

    @property
    def solver(self) -> Any:
        if self._solver is None:
            self._solver = self._make_solver(self.compiled.game)
        return self._solver

    # ------------------------------------------------------------ training

    def _work(self) -> Iterator[Any]:
        while True:
            self.solver.evaluate_and_update_policy()
            self.iteration += 1
            self._avg = None
            steps = self.compiled.num_nodes * self.num_players
            self.total_steps += steps
            if self.nash_conv_every and self.iteration % self.nash_conv_every == 0:
                self.last_nash_conv = self.nash_conv()
            yield steps
            yield ITERATION_DONE

    def nash_conv(self) -> float:
        from icecream_rl.arena.exploitability import table_nash_conv

        return table_nash_conv(self.average_policy(), self.rules, self.max_nodes)

    def metrics(self) -> dict[str, float]:
        out = {"loss": 0.0, "iteration": float(self.iteration), "steps": float(self.total_steps)}
        if self._compiled is not None:
            out["infosets"] = float(len(self._compiled.infosets))
        if self.last_nash_conv is not None:
            out["nash_conv"] = self.last_nash_conv
        return out

    # ------------------------------------------------------------- policy

    def average_policy(self) -> dict[str, np.ndarray]:
        """``infoset_key`` -> probabilities over the full action space."""
        if self._avg is None:
            pol = self.solver.average_policy()
            sums: dict[str, np.ndarray] = {}
            for name, entry in self.compiled.infosets.items():
                row = pol.action_probability_array[pol.state_lookup[name]]
                full = sums.setdefault(entry.key, np.zeros(self.num_actions))
                full[entry.actions] += row[entry.efg_actions]  # both seats may share a key
            self._avg = {k: v / v.sum() if v.sum() > 0 else v for k, v in sums.items()}
        return self._avg

    def _act(self, obs, masks, infos) -> np.ndarray:
        avg = self.average_policy() if self._solver is not None else {}
        actions = np.zeros(len(infos), dtype=np.int64)
        for k, (info, mask) in enumerate(zip(infos, masks)):
            legal = np.flatnonzero(mask)
            p = avg.get(infoset_key(info))
            p = p[legal] if p is not None else np.ones(len(legal))
            p = p / p.sum() if p.sum() > 0 else np.full(len(legal), 1.0 / len(legal))
            actions[k] = legal[int(self.rng.choice(len(legal), p=p))]
        return actions

    def policy_agent(self, frozen: bool) -> Any:
        table = {k: v.copy() for k, v in self.average_policy().items()}
        return CFRPolicyAgent(table, self.num_actions, temperature=1.0)

    # --------------------------------------------------------- checkpoints

    def save_checkpoint(self, path: str):
        manifest = self._manifest("CFRPolicyAgent", {}, "flat", {})
        s = self.solver
        solver_state = {
            "iteration": int(s._iteration),
            "nodes": {name: ({int(a): float(v) for a, v in n.cumulative_regret.items()},
                             {int(a): float(v) for a, v in n.cumulative_policy.items()})
                      for name, n in s._info_state_nodes.items()},
        }
        tables = {"average_policy": {k: v.tolist() for k, v in self.average_policy().items()}}
        self._write(path, {"manifest": manifest.to_dict(), "tables": tables,
                           "solver": solver_state, "last_nash_conv": self.last_nash_conv})
        return manifest

    def load_checkpoint(self, path: str) -> None:
        from open_spiel.python.algorithms import cfr

        ckpt = self._read(path)
        s = self.solver
        s._iteration = int(ckpt["solver"]["iteration"])
        for name, (regret, policy) in ckpt["solver"]["nodes"].items():
            node = s._info_state_nodes[name]
            node.cumulative_regret.clear()
            node.cumulative_regret.update(regret)
            node.cumulative_policy.clear()
            node.cumulative_policy.update(policy)
        cfr._update_current_policy(s._current_policy, s._info_state_nodes)
        self.last_nash_conv = ckpt.get("last_nash_conv")
        self._avg = None


@register_trainer("cfr_full")
class FullWidthCFRTrainer(SpielCFRTrainerBase):
    """Vanilla CFR (alternating updates), OpenSpiel's ``CFRSolver``."""

    algo_name = "cfr_full"

    def _make_solver(self, game: Any) -> Any:
        from open_spiel.python.algorithms import cfr

        return cfr.CFRSolver(game)


@register_trainer("cfr_plus")
class CFRPlusTrainer(SpielCFRTrainerBase):
    """CFR+ (regret matching+, linear averaging), OpenSpiel's ``CFRPlusSolver``."""

    algo_name = "cfr_plus"

    def _make_solver(self, game: Any) -> Any:
        from open_spiel.python.algorithms import cfr

        return cfr.CFRPlusSolver(game)


@register_trainer("dcfr")
class DiscountedCFRTrainer(SpielCFRTrainerBase):
    """Discounted CFR, OpenSpiel's ``DCFRSolver`` (defaults alpha 1.5, beta 0, gamma 2)."""

    algo_name = "dcfr"

    def __init__(self, *args: Any, alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0,
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)

    def _make_solver(self, game: Any) -> Any:
        from open_spiel.python.algorithms import discounted_cfr

        return discounted_cfr.DCFRSolver(game, alpha=self.alpha, beta=self.beta, gamma=self.gamma)
