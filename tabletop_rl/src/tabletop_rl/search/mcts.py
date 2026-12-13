"""Monte Carlo tree search with swappable parts.

- **Evaluator** (:mod:`tabletop_rl.search.evaluators`): network priors/values, or rollouts.
- **Selection** (:mod:`tabletop_rl.search.selection`): ``puct`` (AlphaZero), ``uct``, or
  ``gumbel`` (Gumbel root sampling with sequential halving, PUCT below the root).
- **Chance nodes** are sampled by their probabilities (one child per outcome).
- **N players**: every node stores one value per player; each player picks the move
  best for itself (max^n).
- **Hidden information**: with ``determinize=True`` each simulation starts from a fresh
  ``game.determinize(player, rng)`` and the tree is indexed by action sequence
  (single-observer information-set MCTS); only moves legal in the current sample are
  considered. :func:`pimc_search` is the alternative (independent searches over
  several determinizations, visit counts summed).

Searches are generators that yield the states they need evaluated, so
:func:`run_searches` can evaluate the leaves of many searches in one batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generator, Optional, Sequence

import numpy as np

from tabletop_rl.core.game import CHANCE, Game
from tabletop_rl.search.evaluators import Evaluator
from tabletop_rl.search.selection import MinMaxStats, Selection, build_selection


class Node:
    __slots__ = ("player", "prior", "children", "n", "w", "expanded", "legal", "chance_probs", "legal_idx",
                 "prior_list")

    def __init__(self, num_players: int) -> None:
        self.player: int = -99
        self.prior: Optional[np.ndarray] = None
        self.children: dict[int, "Node"] = {}
        self.n = 0
        self.w = np.zeros(num_players, dtype=np.float64)
        self.expanded = False
        self.legal: Optional[np.ndarray] = None
        self.legal_idx: list[int] = []  # legal actions as ints, and their priors as floats (fast selection)
        self.prior_list: list[float] = []
        self.chance_probs: Optional[tuple[np.ndarray, np.ndarray]] = None

    def q(self, player: int) -> float:
        return float(self.w[player] / self.n) if self.n else 0.0


@dataclass
class SearchResult:
    visits: np.ndarray  # [A] root visit counts
    q: np.ndarray  # [A] root Q for the player to move (nan where unvisited)
    value: np.ndarray  # [P] root value estimate
    policy: np.ndarray  # [A] improved policy target (visits normalised, or Gumbel's completed-Q policy)
    action: int  # the action the search recommends (before any temperature)


class MCTS:
    def __init__(
        self,
        evaluator: Evaluator,
        simulations: int = 100,
        selection: str | dict[str, Any] | Selection = "puct",
        dirichlet_alpha: Optional[float] = None,
        dirichlet_frac: float = 0.25,
        determinize: bool = False,
        normalize_q: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.evaluator = evaluator
        self.simulations = int(simulations)
        self.selection = selection if isinstance(selection, Selection) else build_selection(selection)
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_frac = dirichlet_frac
        self.determinize = determinize
        self.normalize_q = normalize_q
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------ public

    def search(self, game: Game, player: Optional[int] = None) -> SearchResult:
        """Search from ``game`` for the player to move."""
        return run_searches([self.search_gen(game, player)], self.evaluator)[0]

    def search_gen(self, game: Game, player: Optional[int] = None) -> Generator[Game, Any, SearchResult]:
        """Generator form: yields states to evaluate, receives ``(prior, value)``, returns the result."""
        player = game.current_player() if player is None else player
        n_players = game.spec.num_players
        root = Node(n_players)
        stats = MinMaxStats() if self.normalize_q else None
        plan = self.selection.root_plan(self.simulations, self.rng)
        for sim in range(self.simulations):
            state = game.determinize(player, self.rng) if self.determinize else game.clone()
            path = [root]
            node = root
            forced = None
            while True:
                if state.is_terminal():
                    value = np.asarray(state.returns(), dtype=np.float64)
                    break
                cur = state.current_player()
                if cur == CHANCE:
                    node.player = CHANCE
                    node.expanded = True
                    outs = state.chance_outcomes()
                    probs = np.asarray([p for _, p in outs], dtype=np.float64)
                    o = outs[int(self.rng.choice(len(outs), p=probs / probs.sum()))][0]
                    state.apply_chance(o)
                    node = node.children.setdefault(int(o), Node(n_players))
                    path.append(node)
                    continue
                if not node.expanded:
                    prior, value = yield state
                    self._expand(node, state, cur, np.asarray(prior, dtype=np.float64), node is root)
                    value = np.asarray(value, dtype=np.float64)
                    if node is root:
                        self.selection.on_root_expanded(root, plan)
                    break
                # An expanded node already knows its legal actions, unless each simulation
                # samples a different hidden world (determinize), where they can differ.
                legal = state.legal_mask() if self.determinize else node.legal
                if node is root:
                    forced = self.selection.root_action(root, legal, plan, sim, stats)
                a = forced if (node is root and forced is not None) else self.selection.select(node, legal, stats)
                forced = None
                state.step(int(a))
                node = node.children.setdefault(int(a), Node(n_players))
                path.append(node)
            for nd in path:
                nd.n += 1
                nd.w += value
                if stats is not None and nd.n:
                    stats.update(float(nd.w[player] / nd.n))
        return self._result(root, player, plan, stats, game.spec.num_actions)

    # ------------------------------------------------------------ internals

    def _expand(self, node: Node, state: Game, player: int, prior: np.ndarray, is_root: bool) -> None:
        legal = state.legal_mask()
        prior = prior * legal
        s = prior.sum()
        prior = prior / s if s > 0 else legal / legal.sum()
        if is_root and self.dirichlet_alpha:
            idx = np.flatnonzero(legal)
            noise = self.rng.dirichlet([self.dirichlet_alpha] * len(idx))
            prior = prior.copy()
            prior[idx] = (1 - self.dirichlet_frac) * prior[idx] + self.dirichlet_frac * noise
        node.player = player
        node.prior = prior
        node.legal = legal
        node.legal_idx = np.flatnonzero(legal).tolist()
        node.prior_list = prior.tolist()
        node.expanded = True

    def _result(self, root: Node, player: int, plan: Any, stats, num_actions: int) -> SearchResult:
        visits = np.zeros(num_actions, dtype=np.float64)
        q = np.full(num_actions, np.nan)
        for a, ch in root.children.items():
            visits[a] = ch.n
            if ch.n:
                q[a] = ch.q(player)
        value = root.w / max(1, root.n)
        policy, action = self.selection.root_policy(root, visits, q, plan, stats)
        return SearchResult(visits, q, value, policy, action)


def run_searches(gens: Sequence[Generator], evaluator: Evaluator) -> list[SearchResult]:
    """Drive several search generators, batching their leaf evaluations."""
    results: list[Optional[SearchResult]] = [None] * len(gens)
    pending: dict[int, Game] = {}
    for i, g in enumerate(gens):
        try:
            pending[i] = next(g)
        except StopIteration as e:
            results[i] = e.value
    while pending:
        idx = list(pending)
        priors, values = evaluator.evaluate([pending[i] for i in idx])
        nxt: dict[int, Game] = {}
        for i, pr, v in zip(idx, priors, values):
            try:
                nxt[i] = gens[i].send((pr, v))
            except StopIteration as e:
                results[i] = e.value
        pending = nxt
    return results  # type: ignore[return-value]


def pimc_search(mcts: MCTS, game: Game, player: int, worlds: int = 8) -> SearchResult:
    """Perfect-information Monte Carlo: search ``worlds`` determinizations independently, sum visits."""
    gens = []
    for _ in range(worlds):
        world = game.determinize(player, mcts.rng)
        sub = MCTS(mcts.evaluator, max(1, mcts.simulations // worlds), mcts.selection, mcts.dirichlet_alpha,
                   mcts.dirichlet_frac, determinize=False, normalize_q=mcts.normalize_q,
                   seed=int(mcts.rng.integers(0, 2**31 - 1)))
        gens.append(sub.search_gen(world, player))
    res = run_searches(gens, mcts.evaluator)
    visits = sum(r.visits for r in res)
    value = np.mean([r.value for r in res], axis=0)
    with np.errstate(invalid="ignore"):
        q = np.nanmean(np.stack([r.q for r in res]), axis=0)
    policy = visits / max(1.0, visits.sum())
    return SearchResult(visits, q, value, policy, int(np.argmax(visits)))
