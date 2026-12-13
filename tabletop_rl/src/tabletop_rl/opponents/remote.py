"""Learners in their own processes, for ``league.parallel: true``.

In a league round the games themselves (engine steps, observations) usually
take a small share of the time; the learners' own work (gradient steps inside
``emit``, forward passes, updates in ``end_collect``, private tree search)
takes the rest. So the league parallelises learners, not
tables: each learner lives in a worker process, and the league talks to a
:class:`RemoteLearner` stand-in with the same learner interface.

How the work overlaps:

- **Policy requests** go out to every learner before any reply is read
  (``MultiSeatCollector.step_many``), so their forward passes run at once.
- **Transitions are learned from asynchronously.** A worker answers a policy
  request straight away and learns from the transitions it has been sent
  (DQN's and NFSP's gradient steps happen there) whenever the league has
  nothing for it, as in IMPALA-style actor-learner setups. At most
  ``max_backlog`` transitions wait, and every other call (``end_collect``,
  checkpoints, ...) first learns from all of them, so a learner acts on
  weights at most one round behind where an in-process learner would be.
- **Round-end work** (``end_collect``, checkpoints) starts in every worker
  before the league waits for any.
- **Private training** of tree-search learners (MCCFR, Deep CFR, ESCHER) runs
  in the background too: it starts when a round ends and goes on between that
  learner's policy requests during the next round; its engine steps are
  counted against the budget one round later.

Only small messages cross the pipes: a worker keeps each decision it made
(observation, mask, action, and whatever its ``policy_fn`` wanted kept), and
the league reports a finished transition as two decision ids, a reward and the
final returns. Learners that read the live games (``uses_live_games``: search,
infostate keys, a privileged critic) get a copy of each game they decide in,
with the request.

Parallel runs are not reproducible run to run (the asynchrony depends on
timing) and differ from in-process runs; use in-process leagues
(``parallel: false``, the default) for exact reproducibility.
"""

from __future__ import annotations

import io
import multiprocessing as mp
import traceback
import weakref
from collections import deque
from typing import Any, Optional

STATIC_ATTRS = ("plays_to_learn", "algo_name", "uses_live_games", "num_players", "eval_temperature", "has_model")


class _WorkerContext:
    """The worker's stand-in for the collector's PolicyContext: the game copies sent with requests."""

    def __init__(self, spec: Any) -> None:
        self.games: dict[int, Any] = {}
        self.spec = spec

    def game(self, env: int) -> Any:
        try:
            return self.games[env]
        except KeyError:
            raise RuntimeError("this learner reads live games but was sent none; set uses_live_games = True "
                               "on its trainer class") from None


def _serve(conn: Any, sub_cfg: dict[str, Any], max_steps: int, threads: int, max_backlog: int) -> None:
    import torch

    torch.set_num_threads(max(1, int(threads)))
    try:
        from tabletop_rl.experiments.pipeline import build_run
        from tabletop_rl.rollout.collector import SeatTransition

        sub_cfg = dict(sub_cfg)
        device = sub_cfg.pop("_device", None) or "auto"
        trainer = build_run(sub_cfg, device=device, max_steps=max_steps).trainer
        statics = {"plays_to_learn": True, "uses_live_games": True}
        statics.update({a: getattr(trainer, a) for a in STATIC_ATTRS if hasattr(trainer, a)})
        statics["has_model"] = getattr(trainer, "model", None) is not None
        conn.send(("ok", statics))
        ctx = _WorkerContext(trainer.spec)
        decisions: dict[int, tuple] = {}  # id -> (env, seat, obs, mask, action, meta)
        next_id = 0
        backlog: deque = deque()  # (decision, reward, done, next decision, returns) not learned from yet
        job = {"left": 0, "used": 0}  # private training (tree learners) in the background

        def private_step() -> None:
            from tabletop_rl.algos.tree_base import ITERATION_DONE

            out = trainer._advance()  # one traversal, a gradient step, or the end of an iteration
            if out is not ITERATION_DONE:
                job["used"] += int(out)
                job["left"] -= int(out)

        def finish_private() -> None:
            while job["left"] > 0:
                private_step()

        def learn_one() -> None:
            old, reward, done, nxt, returns = backlog.popleft()
            env, seat, obs, mask, action, meta = decisions.pop(old)
            n = decisions[nxt] if nxt is not None else None
            trainer.emit(SeatTransition(
                env=env, seat=seat, obs=obs, mask=mask, action=action, reward=reward, done=done,
                next_obs=n[2] if n else None, next_mask=n[3] if n else None, meta=meta, returns=returns,
            ))

        while True:
            # Learn from waiting transitions while the league has nothing for us.
            if (backlog or job["left"] > 0) and not conn.poll():
                learn_one() if backlog else private_step()
                continue
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break  # the league has gone
            op = msg[0]
            if op == "emits":
                backlog.extend(msg[1])
                continue
            if op == "policy":
                while len(backlog) > max_backlog:  # bounded staleness
                    learn_one()
            elif op != "private_start":
                while backlog:  # everything else sees every transition learned from
                    learn_one()
                if op in ("snapshot", "private_result", "get", "stop") or (
                        op == "call" and msg[1] in ("save_checkpoint", "load_checkpoint")):
                    finish_private()  # these see the private training finished, too
            if op == "stop":
                break
            if op == "policy":
                _, seat, idxs, obs, masks, games, count = msg
                if games is not None:
                    ctx.games = games
                trainer.total_steps += count
                actions, metas = trainer.policy_fn(seat, idxs, obs, masks, ctx)
                for j, i in enumerate(idxs):
                    decisions[next_id] = (i, seat, obs[j], masks[j], int(actions[j]),
                                          metas[j] if metas is not None else None)
                    next_id += 1
                conn.send(("ok", actions))
            elif op == "bind":
                trainer.bind_envs(msg[1])
            elif op == "private_start":
                job["left"] += int(msg[1])
            elif op == "private_result":
                conn.send(("ok", (job["used"], trainer.metrics())))
                job["used"] = 0
            elif op == "call":
                _, name, args, reply = msg
                value = getattr(trainer, name)(*args)
                if reply:
                    conn.send(("ok", value))
            elif op == "snapshot":  # as bytes: pickled tensors would go through shared memory
                buf = io.BytesIO()
                torch.save(trainer.snapshot_agents(), buf)
                conn.send(("ok", buf.getvalue()))
            elif op == "get":  # a method is reported as such and then called remotely
                if not hasattr(trainer, msg[1]):
                    conn.send(("ok", ("missing", None)))
                else:
                    value = getattr(trainer, msg[1])
                    conn.send(("ok", ("method", None) if callable(value) else ("value", value)))
            else:
                raise ValueError(f"unknown request {op!r}")
    except KeyboardInterrupt:
        pass  # Ctrl-C reaches every process; the league saves and stops us
    except BaseException:
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:  # noqa: BLE001
            pass
    finally:
        conn.close()


class RemoteLearnerError(RuntimeError):
    pass


class _Pending:
    """A reply the league will read later."""

    def __init__(self, owner: "RemoteLearner", ids: Optional[list[int]] = None) -> None:
        self.owner = owner
        self.ids = ids

    def result(self) -> Any:
        value = self.owner._recv()
        if self.ids is not None:  # a policy reply: actions, and decision ids as the metas
            return value, self.ids
        return value


class RemoteLearner:
    """The league-side stand-in for a trainer running in a worker process."""

    def __init__(self, name: str, sub_cfg: dict[str, Any], max_steps: int, threads: int = 1,
                 max_backlog: int = 256, context: Optional[Any] = None) -> None:
        ctx = context or mp.get_context("spawn")
        self.name = name
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_serve, args=(child, sub_cfg, max_steps, threads, max_backlog),
                                 name=f"learner-{name}", daemon=True)
        self._proc.start()
        child.close()
        self._statics: Optional[dict[str, Any]] = None
        self._next_id = 0  # mirrors the worker's decision ids
        self._outbox: list[tuple] = []  # finished transitions not sent yet
        self._awaiting: dict[tuple[int, int], tuple[int, float]] = {}  # (env, seat) -> (decision, reward)
        self._finalizer = weakref.finalize(self, RemoteLearner._shutdown, self._conn, self._proc)

    def wait_ready(self) -> None:
        if self._statics is None:
            self._statics = self._recv()

    # -------------------------------------------------------- transport

    def _send(self, msg: tuple) -> None:
        try:
            if self._outbox:
                self._conn.send(("emits", self._outbox))
                self._outbox = []
            self._conn.send(msg)
        except (BrokenPipeError, ConnectionResetError, EOFError):
            self._recv()  # surfaces the worker's error, if it sent one
            raise RemoteLearnerError(f"learner {self.name!r}: its process has stopped") from None

    def _recv(self) -> Any:
        try:
            kind, value = self._conn.recv()
        except (EOFError, ConnectionResetError):
            self._proc.join(timeout=1)
            code = self._proc.exitcode
            why = ""
            if code is not None and code < 0:
                why = f" (killed by signal {-code}{', likely out of memory' if code == -9 else ''})"
            elif code:
                why = f" (exit code {code})"
            raise RemoteLearnerError(f"learner {self.name!r}: its process stopped unexpectedly{why}") from None
        if kind == "err":
            raise RemoteLearnerError(f"learner {self.name!r} failed in its process:\n{value}")
        return value

    def call(self, name: str, *args: Any) -> Any:
        self._send(("call", name, args, True))
        return self._recv()

    def start(self, name: str, *args: Any) -> _Pending:
        """Begin a call whose result is read later with ``.result()``."""
        self._send(("call", name, args, True))
        return _Pending(self)

    def tell(self, name: str, *args: Any) -> None:
        """A call whose result is not needed."""
        self._send(("call", name, args, False))

    # ------------------------------------------------- learner interface

    def __getattr__(self, attr: str) -> Any:
        statics = self.__dict__.get("_statics")
        if statics is not None and attr in statics:
            return statics[attr]
        if attr.startswith("_") or attr in STATIC_ATTRS:
            raise AttributeError(attr)
        self._send(("get", attr))
        kind, value = self._recv()
        if kind == "missing":
            raise AttributeError(f"{self.name!r} has no attribute {attr!r}")
        if kind == "method":
            return lambda *args: self.call(attr, *args)
        return value

    def bind_envs(self, num_envs: int) -> None:
        self._send(("bind", num_envs))

    def on_episode_start(self, env: int, learner_seats: list[int]) -> None:
        self.tell("on_episode_start", env, learner_seats)

    def begin_collect(self) -> None:
        self.tell("begin_collect")

    def submit_policy(self, seat: int, idxs: list[int], obs: Any, masks: Any, ctx: Any, count: int) -> _Pending:
        games = {i: ctx.game(i) for i in idxs} if self._statics.get("uses_live_games") else None
        self._send(("policy", seat, list(idxs), obs, masks, games, int(count)))
        ids = list(range(self._next_id, self._next_id + len(idxs)))
        self._next_id += len(idxs)
        for j, i in enumerate(idxs):  # this decision is the next state of the seat's previous one
            prev = self._awaiting.pop((i, seat), None)
            if prev is not None:
                self._outbox.append((prev[0], prev[1], False, ids[j], None))
        return _Pending(self, ids)

    def emit(self, t: Any) -> None:
        """``t.meta`` is the id of the decision the transition starts from."""
        if t.meta is None:
            return  # a decision made outside the worker (a tree learner's table copy)
        if t.done:
            self._outbox.append((t.meta, float(t.reward), True, None, t.returns))
        else:  # its next state is this seat's decision in the policy request coming next
            self._awaiting[(t.env, t.seat)] = (t.meta, float(t.reward))

    def start_private(self, engine_steps: int) -> None:
        """Begin private training (tree learners) in the background, between policy requests."""
        self._send(("private_start", int(engine_steps)))

    def private_result(self) -> tuple[int, dict[str, float]]:
        """Finish the private training started so far: (engine steps used, metrics)."""
        self._send(("private_result",))
        return self._recv()

    def snapshot_agents(self) -> list[Any]:
        import torch

        self._send(("snapshot",))
        return torch.load(io.BytesIO(self._recv()), weights_only=False)

    def save_checkpoint(self, path: str) -> Any:
        return self.call("save_checkpoint", path)

    def load_checkpoint(self, path: str) -> None:
        self.call("load_checkpoint", path)

    def close(self) -> None:
        self._finalizer()

    @staticmethod
    def _shutdown(conn: Any, proc: Any) -> None:
        try:
            conn.send(("stop",))
        except Exception:  # noqa: BLE001
            pass
        proc.join(timeout=5)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        conn.close()
