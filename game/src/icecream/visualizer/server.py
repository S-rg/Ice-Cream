"""Lightweight HTTP server for Ice Cream visualizer live play and replay playback."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Optional
import urllib.parse
import webbrowser
import numpy as np

from icecream._core.actions import ActionLayout
from icecream._core.cards import NONE_CARD, card_to_str
from icecream._core.config import RuleConfig
from icecream._core.engine import Game
from icecream._core.phases import Phase
from icecream.players import HeuristicPlayer, Player, RandomPlayer
from icecream.replay import (
    ReplayFrame,
    SavedGame,
    _capture_frame,
    _json_default,
    load_replay,
    save_replay,
)

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_SAVED_GAMES_DIR = Path.cwd() / "saved_games"

# Extra seat types offered in the "New Game" dialog, beyond human/heuristic/random.
# Each maps a type value to (label shown in the UI, factory). The factory gets
# (seat, rules, seed) and returns a Player. Other packages register types here
# (icecream_rl.play registers trained checkpoints) so this package stays free
# of machine-learning dependencies.
PlayerFactory = Callable[[int, RuleConfig, int], Player]
PLAYER_TYPES: dict[str, tuple[str, PlayerFactory]] = {}


def register_player_type(value: str, label: str, factory: PlayerFactory) -> None:
    """Offer ``value`` as a seat type in the UI, built by ``factory(seat, rules, seed)``."""
    PLAYER_TYPES[value] = (label, factory)


def player_type_options() -> list[dict[str, str]]:
    builtin = [
        {"value": "human", "label": "Human"},
        {"value": "heuristic", "label": "Heuristic Bot"},
        {"value": "random", "label": "Random Bot"},
    ]
    return builtin + [{"value": v, "label": lab} for v, (lab, _) in PLAYER_TYPES.items()]


class PlayerSetupError(ValueError):
    """A configured seat could not be created (unknown type, incompatible agent)."""


class LiveGameSession:
    """Manages the in-memory state of an active live game."""

    def __init__(
        self,
        rules: RuleConfig,
        seed: int,
        player_configs: list[dict[str, str]],
        title: str = "Live Ice Cream Game",
    ) -> None:
        self.rules = rules
        self.seed = seed
        self.title = title
        self.player_configs = player_configs
        self.num_players = rules.num_players
        self.layout = ActionLayout(rules.num_players, rules.max_slots)

        self.player_names = [
            cfg.get("name", f"Player {i}") for i, cfg in enumerate(player_configs)
        ]
        self.player_types = [cfg.get("type", "heuristic") for cfg in player_configs]

        self.players: list[Optional[Player]] = []
        for i, cfg in enumerate(player_configs):
            ptype = cfg.get("type", "heuristic")
            if ptype.lower() == "heuristic":
                bot = HeuristicPlayer()
                bot.reset(i, rules, seed * 100 + i)
                self.players.append(bot)
            elif ptype.lower() == "random":
                bot = RandomPlayer()
                bot.reset(i, rules, seed * 100 + i)
                self.players.append(bot)
            elif ptype in PLAYER_TYPES:
                label, factory = PLAYER_TYPES[ptype]
                try:
                    bot = factory(i, rules, seed * 100 + i)
                except Exception as exc:
                    raise PlayerSetupError(f"Seat {i} ({label}): {exc}") from exc
                self.players.append(bot)
            elif ptype.lower() == "human":
                self.players.append(None)
            else:
                raise PlayerSetupError(f"Seat {i}: unknown player type '{ptype}'")

        self.game = Game(rules)
        self.game.reset(seed)

        self.actions_taken: list[tuple[int, int]] = []
        self.frames: list[ReplayFrame] = []
        # Initial frame (step 0)
        self.frames.append(
            _capture_frame(self.game, step=0, action=None, action_player=None, events=[])
        )

    @property
    def current_player(self) -> int:
        return self.game.current_player

    @property
    def is_human_turn(self) -> bool:
        if self.game.is_terminal:
            return False
        return self.players[self.current_player] is None

    @property
    def is_terminal(self) -> bool:
        return self.game.is_terminal

    def legal_actions(self) -> list[dict[str, Any]]:
        """Return decoded list of legal actions for the active player."""
        if self.is_terminal:
            return []
        mask = self.game.legal_mask()
        indices = np.flatnonzero(mask)
        res = []
        for idx in indices:
            act_id = int(idx)
            name, detail = self.layout.decode_action(act_id)
            res.append(
                {
                    "action_id": act_id,
                    "name": name,
                    "detail": {
                        k: int(v) if isinstance(v, (int, np.integer)) else v
                        for k, v in detail.items()
                    },
                }
            )
        return res

    def step(self, action: Optional[int] = None) -> dict[str, Any]:
        """Execute one step (either human choice or bot auto-decision)."""
        if self.is_terminal:
            return {"error": "Game is already over"}

        seat = self.current_player
        mask = self.game.legal_mask()
        bot = self.players[seat]

        if bot is not None:
            # Bot turn
            info = self.game.infoset(seat)
            chosen_action = bot.act(info, mask)
        else:
            # Human turn
            if action is None:
                return {"error": f"Action required for human player {seat}"}
            if not mask[action]:
                return {"error": f"Action {action} is illegal in current phase"}
            chosen_action = action

        self.actions_taken.append((seat, chosen_action))
        step_res = self.game.step(chosen_action)

        # Notify bots of public events
        for ev in step_res.events:
            for p in self.players:
                if p is not None:
                    p.observe(ev)

        step_idx = len(self.actions_taken)
        frame = _capture_frame(
            self.game,
            step=step_idx,
            action=chosen_action,
            action_player=seat,
            events=step_res.events,
        )
        self.frames.append(frame)

        return self.get_state()

    def step_auto(self, max_steps: int = 50) -> dict[str, Any]:
        """Step bots repeatedly until human turn or terminal."""
        steps_run = 0
        while not self.is_terminal and not self.is_human_turn and steps_run < max_steps:
            self.step(action=None)
            steps_run += 1
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        """Return the current complete session state."""
        current_frame = self.frames[-1]
        winner = None
        scores = None
        if self.is_terminal:
            scores = [float(s) for s in self.game.returns()]
            winner = int(np.argmin(scores))

        return {
            "title": self.title,
            "seed": self.seed,
            "num_players": self.num_players,
            "player_names": self.player_names,
            "player_types": self.player_types,
            "current_player": self.current_player if not self.is_terminal else -1,
            "is_human_turn": self.is_human_turn,
            "is_terminal": self.is_terminal,
            "winner": winner,
            "scores": scores or current_frame.scores,
            "legal_actions": self.legal_actions(),
            "frame": asdict(current_frame),
            "step_count": len(self.actions_taken),
        }

    def to_saved_game(self) -> SavedGame:
        """Convert this live session into a SavedGame."""
        scores = [float(s) for s in self.game.returns()] if self.is_terminal else self.frames[-1].scores
        winner = int(np.argmin(scores)) if self.is_terminal else None
        winner_name = self.player_names[winner] if winner is not None else "In Progress"

        metadata = {
            "title": self.title,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "seed": self.seed,
            "num_players": self.num_players,
            "player_names": self.player_names,
            "player_types": self.player_types,
            "winner": winner,
            "winner_name": winner_name,
            "scores": scores,
            "total_turns": self.game.state.turn if self.game.state else 0,
            "total_steps": len(self.actions_taken),
        }

        return SavedGame(
            version="1.0",
            metadata=metadata,
            rules=self.rules,
            seed=self.seed,
            player_names=self.player_names,
            actions=self.actions_taken,
            frames=self.frames,
        )


class VisualizerRequestHandler(SimpleHTTPRequestHandler):
    """HTTP request handler supporting static visualizer UI and REST APIs."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    @property
    def server_app(self) -> VisualizerServer:
        return self.server  # type: ignore

    def do_GET(self) -> None:
        url_parts = urllib.parse.urlparse(self.path)
        path = url_parts.path

        if path.startswith("/api/replays"):
            self._handle_get_replays()
        elif path.startswith("/api/replay/"):
            filename = urllib.parse.unquote(path[len("/api/replay/") :])
            self._handle_get_replay_file(filename)
        elif path == "/api/live/state":
            self._handle_get_live_state()
        elif path == "/api/player_types":
            self._send_json({"player_types": player_type_options()})
        elif path == "/api/health":
            self._send_json({"status": "ok", "version": "0.1.0"})
        else:
            # Static file serving
            super().do_GET()

    def do_POST(self) -> None:
        url_parts = urllib.parse.urlparse(self.path)
        path = url_parts.path
        body = self._read_json_body()

        if path == "/api/live/new":
            self._handle_new_live_game(body)
        elif path == "/api/live/step":
            self._handle_live_step(body)
        elif path == "/api/live/auto":
            self._handle_live_auto(body)
        elif path == "/api/replay/save":
            self._handle_save_replay(body)
        elif path == "/api/replay/upload":
            self._handle_upload_replay(body)
        else:
            self._send_json({"error": "Endpoint not found"}, status=404)

    def _read_json_body(self) -> dict[str, Any]:
        content_len = int(self.headers.get("Content-Length", 0))
        if content_len == 0:
            return {}
        try:
            raw = self.rfile.read(content_len)
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, default=_json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _handle_get_replays(self) -> None:
        saved_dir = self.server_app.saved_games_dir
        saved_dir.mkdir(parents=True, exist_ok=True)
        replays = []
        for file in sorted(saved_dir.glob("*.json")):
            try:
                with open(file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                meta = data.get("metadata", {})
                replays.append(
                    {
                        "filename": file.name,
                        "title": meta.get("title", file.stem),
                        "timestamp": meta.get("timestamp", ""),
                        "num_players": meta.get("num_players", data.get("rules", {}).get("num_players", 2)),
                        "winner_name": meta.get("winner_name", "Unknown"),
                        "winner": meta.get("winner"),
                        "scores": meta.get("scores", []),
                        "total_steps": meta.get("total_steps", len(data.get("actions", []))),
                    }
                )
            except Exception as e:
                replays.append({"filename": file.name, "title": file.stem, "error": str(e)})

        self._send_json({"replays": replays})

    def _handle_get_replay_file(self, filename: str) -> None:
        saved_dir = self.server_app.saved_games_dir
        target = saved_dir / filename
        if not target.exists() or not target.is_file():
            self._send_json({"error": f"Replay '{filename}' not found"}, status=404)
            return
        try:
            saved = load_replay(target)
            self._send_json(saved.to_dict())
        except Exception as e:
            self._send_json({"error": f"Failed to load replay: {e}"}, status=500)

    def _handle_save_replay(self, body: dict[str, Any]) -> None:
        session = self.server_app.live_session
        if session is None:
            self._send_json({"error": "No active live game session to save"}, status=400)
            return

        filename = body.get("filename")
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"game_{timestamp}.json"
        if not filename.endswith(".json"):
            filename += ".json"

        target = self.server_app.saved_games_dir / filename
        saved = session.to_saved_game()
        saved.save(target)
        self._send_json({"status": "saved", "filename": filename, "path": str(target)})

    def _handle_upload_replay(self, body: dict[str, Any]) -> None:
        try:
            saved = SavedGame.from_dict(body)
            # If user wanted to persist it
            save_name = body.get("save_as")
            if save_name:
                if not save_name.endswith(".json"):
                    save_name += ".json"
                target = self.server_app.saved_games_dir / save_name
                saved.save(target)
            self._send_json(saved.to_dict())
        except Exception as e:
            self._send_json({"error": f"Invalid replay data: {e}"}, status=400)

    def _handle_new_live_game(self, body: dict[str, Any]) -> None:
        num_players = int(body.get("num_players", 2))
        max_slots = int(body.get("max_slots", 4))
        powers_enabled = bool(body.get("powers_enabled", True))
        matching_enabled = bool(body.get("matching_enabled", True))
        penalty_enabled = bool(body.get("penalty_enabled", False))
        stop_enabled = bool(body.get("stop_enabled", True))
        seed = int(body.get("seed", np.random.randint(0, 100000)))

        rules = RuleConfig(
            num_players=num_players,
            max_slots=max_slots,
            powers_enabled=powers_enabled,
            matching_enabled=matching_enabled,
            penalty_enabled=penalty_enabled,
            stop_enabled=stop_enabled,
        )

        players_cfg = body.get("players")
        if not players_cfg:
            players_cfg = [{"type": "human", "name": "You"}]
            for i in range(1, num_players):
                players_cfg.append({"type": "heuristic", "name": f"Bot {i}"})

        title = body.get("title", f"Live Game ({num_players} Players)")

        try:
            self.server_app.live_session = LiveGameSession(
                rules=rules,
                seed=seed,
                player_configs=players_cfg,
                title=title,
            )
        except PlayerSetupError as exc:
            self._send_json({"error": str(exc)}, status=400)
            return

        self._send_json(self.server_app.live_session.get_state())

    def _handle_get_live_state(self) -> None:
        session = self.server_app.live_session
        if session is None:
            self._send_json({"session_active": False})
            return
        state = session.get_state()
        state["session_active"] = True
        self._send_json(state)

    def _handle_live_step(self, body: dict[str, Any]) -> None:
        session = self.server_app.live_session
        if session is None:
            self._send_json({"error": "No active live game session"}, status=400)
            return

        action = body.get("action")
        if action is not None:
            action = int(action)

        res = session.step(action)
        self._send_json(res)

    def _handle_live_auto(self, body: dict[str, Any]) -> None:
        session = self.server_app.live_session
        if session is None:
            self._send_json({"error": "No active live game session"}, status=400)
            return

        max_steps = int(body.get("max_steps", 50))
        res = session.step_auto(max_steps=max_steps)
        self._send_json(res)


class VisualizerServer(HTTPServer):
    """Subclassed HTTPServer holding active game session and saved games directory."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        saved_games_dir: Path | None = None,
    ) -> None:
        super().__init__(server_address, VisualizerRequestHandler)
        self.saved_games_dir = saved_games_dir or DEFAULT_SAVED_GAMES_DIR
        self.live_session: Optional[LiveGameSession] = None


def find_available_port(start_port: int = 8765, max_tries: int = 20) -> int:
    """Find an available TCP port starting from start_port."""
    import socket

    for p in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start_port


def start_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    saved_games_dir: Path | None = None,
    open_browser: bool = False,
) -> VisualizerServer:
    """Start and run the visualizer server."""
    actual_port = find_available_port(port)
    server = VisualizerServer((host, actual_port), saved_games_dir=saved_games_dir)
    url = f"http://{host}:{actual_port}"
    print(f"\n🍦 Ice Cream Visualizer running at: {url}")
    print(f"📁 Saved games directory: {server.saved_games_dir.resolve()}")
    print("Press Ctrl+C to stop the server.\n")

    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    return server
