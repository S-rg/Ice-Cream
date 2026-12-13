"""Selection rules for MCTS: ``puct``, ``uct`` and ``gumbel``.

A rule decides which child to descend into, and at the root may also fix the
visit schedule and the final policy (Gumbel). Add your own by subclassing
:class:`Selection` and registering it with :func:`register_selection`.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np

SELECTIONS: dict[str, Callable[..., "Selection"]] = {}


def register_selection(name: str):
    def deco(cls):
        SELECTIONS[name] = cls
        return cls

    return deco


def build_selection(cfg: str | dict[str, Any]) -> "Selection":
    if isinstance(cfg, str):
        cfg = {"type": cfg}
    cfg = dict(cfg)
    t = cfg.pop("type", "puct")
    try:
        return SELECTIONS[t](**cfg)
    except KeyError:
        raise KeyError(f"Unknown selection {t!r}; choose from {sorted(SELECTIONS)}") from None


class MinMaxStats:
    """Running min/max of values seen in the tree, to scale Q into [0, 1] (MuZero)."""

    def __init__(self) -> None:
        self.lo, self.hi = math.inf, -math.inf

    def update(self, v: float) -> None:
        self.lo = min(self.lo, v)
        self.hi = max(self.hi, v)

    def normalize(self, v: float) -> float:
        if self.hi > self.lo:
            return (v - self.lo) / (self.hi - self.lo)
        return 0.5


def _norm(stats: Optional[MinMaxStats], v: float) -> float:
    return stats.normalize(v) if stats is not None else v


class Selection:
    def root_plan(self, simulations: int, rng: np.random.Generator) -> Any:
        return None

    def on_root_expanded(self, root, plan: Any) -> None:
        pass

    def root_action(self, root, legal: np.ndarray, plan: Any, sim: int, stats) -> Optional[int]:
        """An action to force at the root this simulation, or None to use :meth:`select`."""
        return None

    def select(self, node, legal: np.ndarray, stats) -> int:
        raise NotImplementedError

    def root_policy(self, root, visits: np.ndarray, q: np.ndarray, plan: Any, stats) -> tuple[np.ndarray, int]:
        total = visits.sum()
        policy = visits / total if total > 0 else (root.legal / root.legal.sum()).astype(np.float64)
        return policy, int(np.argmax(visits))


@register_selection("puct")
class PUCT(Selection):
    """AlphaZero: ``Q + c_puct * P * sqrt(N) / (1 + n)``. Unvisited children get ``fpu`` (default:
    the parent's own value)."""

    def __init__(self, c_puct: float = 1.5, fpu: Optional[float] = None) -> None:
        self.c = float(c_puct)
        self.fpu = fpu

    def select(self, node, legal, stats):
        p = node.player
        sqrt_n = math.sqrt(max(1, node.n))
        parent_q = _norm(stats, node.q(p)) if self.fpu is None else self.fpu
        best, best_a = -math.inf, -1
        acts = node.legal_idx if legal is node.legal and node.legal_idx else np.flatnonzero(legal).tolist()
        prior = node.prior_list or node.prior.tolist()
        children = node.children
        c = self.c * sqrt_n
        for a in acts:
            ch = children.get(a)
            if ch is not None and ch.n:
                q = _norm(stats, float(ch.w[p]) / ch.n)
                n = ch.n
            else:
                q, n = parent_q, 0
            score = q + c * prior[a] / (1 + n)
            if score > best:
                best, best_a = score, a
        return best_a


@register_selection("uct")
class UCT(Selection):
    """UCB1: unvisited children first, then ``Q + c * sqrt(ln N / n)``. Ignores priors."""

    def __init__(self, c: float = 1.4) -> None:
        self.c = float(c)

    def select(self, node, legal, stats):
        p = node.player
        legal_a = np.flatnonzero(legal)
        unvisited = [int(a) for a in legal_a if int(a) not in node.children or node.children[int(a)].n == 0]
        if unvisited:
            return unvisited[0] if len(unvisited) == 1 else int(np.random.default_rng(node.n).choice(unvisited))
        log_n = math.log(max(1, node.n))
        return int(max(legal_a, key=lambda a: _norm(stats, node.children[int(a)].q(p))
                       + self.c * math.sqrt(log_n / node.children[int(a)].n)))


@register_selection("gumbel")
class Gumbel(PUCT):
    """Gumbel root search (Danihelka et al., 2022): sample ``m`` actions without replacement with the
    Gumbel-top-k trick, share the simulations between them by sequential halving, and return the
    completed-Q improved policy as the training target. Below the root, PUCT."""

    def __init__(self, max_considered: int = 16, c_visit: float = 50.0, c_scale: float = 1.0,
                 c_puct: float = 1.5) -> None:
        super().__init__(c_puct)
        self.m = int(max_considered)
        self.c_visit = float(c_visit)
        self.c_scale = float(c_scale)

    def root_plan(self, simulations, rng):
        return {"sims": simulations, "rng": rng, "queue": [], "cands": None, "g": None}

    def on_root_expanded(self, root, plan):
        legal = np.flatnonzero(root.legal)
        g = plan["rng"].gumbel(size=len(root.prior))
        plan["g"] = g
        logits = np.log(np.maximum(root.prior, 1e-12))
        plan["logits"] = logits
        order = sorted(legal, key=lambda a: -(g[a] + logits[a]))
        plan["cands"] = [int(a) for a in order[: max(1, min(self.m, len(legal)))]]
        plan["phases"] = max(1, math.ceil(math.log2(len(plan["cands"])))) if len(plan["cands"]) > 1 else 1

    def _sigma(self, root, q: float, stats) -> float:
        max_n = max((ch.n for ch in root.children.values()), default=0)
        return (self.c_visit + max_n) * self.c_scale * _norm(stats, q)

    def _score(self, root, a: int, plan, stats) -> float:
        ch = root.children.get(a)
        q = ch.q(root.player) if ch is not None and ch.n else root.q(root.player)
        return plan["g"][a] + plan["logits"][a] + self._sigma(root, q, stats)

    def root_action(self, root, legal, plan, sim, stats):
        if plan["cands"] is None:
            return None
        if not plan["queue"]:
            cands = plan["cands"]
            if plan.get("started"):
                keep = max(1, len(cands) // 2)
                cands = sorted(cands, key=lambda a: -self._score(root, a, plan, stats))[:keep]
                plan["cands"] = cands
            plan["started"] = True
            per = max(1, plan["sims"] // (plan["phases"] * len(cands)))
            plan["queue"] = [a for _ in range(per) for a in cands]
        a = plan["queue"].pop(0)
        return a if legal[a] else None

    def root_policy(self, root, visits, q, plan, stats):
        if plan["cands"] is None:
            return super().root_policy(root, visits, q, plan, stats)
        v = root.q(root.player)
        completed = np.where(np.isnan(q), v, q)
        z = plan["logits"] + np.asarray([self._sigma(root, float(c), stats) for c in completed])
        z = np.where(root.legal, z, -np.inf)
        pol = np.exp(z - z.max())
        pol /= pol.sum()
        action = max(plan["cands"], key=lambda a: self._score(root, a, plan, stats))
        return pol, int(action)
