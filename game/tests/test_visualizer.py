"""Unit tests for the Ice Cream visualizer server and API endpoints."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
import pytest

from icecream import RuleConfig
from icecream.visualizer.server import VisualizerServer, find_available_port


@pytest.fixture
def test_server():
    """Spin up a VisualizerServer on an ephemeral port with a temporary saved_games dir."""
    with tempfile.TemporaryDirectory() as tmpdir:
        server = VisualizerServer(("127.0.0.1", 0), saved_games_dir=Path(tmpdir))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        base_url = f"http://127.0.0.1:{port}"
        yield base_url, tmpdir, server

        server.shutdown()
        server.server_close()


def http_get(url: str) -> dict:
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post(url: str, body: dict) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_health_and_static_ui(test_server):
    base_url, _, _ = test_server
    health = http_get(f"{base_url}/api/health")
    assert health["status"] == "ok"
    assert "version" in health

    # Test static index.html serving
    with urllib.request.urlopen(f"{base_url}/") as resp:
        html = resp.read().decode("utf-8")
        assert "Ice Cream" in html
        assert "tab-live" in html


def test_live_game_lifecycle(test_server):
    base_url, _, _ = test_server

    # 1. Create a new live game: Seat 0 Human, Seat 1 Heuristic
    new_game_payload = {
        "num_players": 2,
        "max_slots": 4,
        "powers_enabled": True,
        "matching_enabled": True,
        "stop_enabled": True,
        "seed": 42,
        "players": [
            {"type": "human", "name": "Tester"},
            {"type": "heuristic", "name": "Bot Alpha"},
        ],
    }
    state = http_post(f"{base_url}/api/live/new", new_game_payload)

    assert state["seed"] == 42
    assert state["num_players"] == 2
    assert state["is_human_turn"] is True
    assert len(state["legal_actions"]) > 0

    # 2. Get live state
    queried = http_get(f"{base_url}/api/live/state")
    assert queried["session_active"] is True
    assert queried["current_player"] == 0

    # 3. Human takes DRAW action
    draw_act = next(a for a in state["legal_actions"] if a["name"] == "DRAW")
    step1 = http_post(f"{base_url}/api/live/step", {"action": draw_act["action_id"]})

    assert step1["frame"]["phase"] == "PLACE"
    assert step1["is_human_turn"] is True

    # 4. Human chooses DISCARD
    discard_act = next(a for a in step1["legal_actions"] if a["name"] == "DISCARD")
    step2 = http_post(f"{base_url}/api/live/step", {"action": discard_act["action_id"]})

    # If human still has an action (e.g. REACT phase), pass or take action until bot turn
    while step2["is_human_turn"] and not step2["is_terminal"]:
        pass_act = next(
            (a for a in step2["legal_actions"] if a["name"] == "PASS"),
            step2["legal_actions"][0],
        )
        step2 = http_post(f"{base_url}/api/live/step", {"action": pass_act["action_id"]})

    # 5. Bot Alpha acts: test auto-step bots
    auto_res = http_post(f"{base_url}/api/live/auto", {"max_steps": 5})
    assert "frame" in auto_res
    assert auto_res["step_count"] > step2["step_count"]


def test_replays_api_and_save(test_server):
    base_url, tmpdir, _ = test_server

    # 1. Start live game and make a couple steps
    http_post(
        f"{base_url}/api/live/new",
        {
            "num_players": 2,
            "seed": 999,
            "players": [
                {"type": "heuristic", "name": "Bot 1"},
                {"type": "heuristic", "name": "Bot 2"},
            ],
        },
    )
    # Advance 10 steps of bot play
    http_post(f"{base_url}/api/live/auto", {"max_steps": 10})

    # 2. Save replay
    save_res = http_post(f"{base_url}/api/replay/save", {"filename": "auto_test_game.json"})
    assert save_res["status"] == "saved"
    assert os.path.exists(os.path.join(tmpdir, "auto_test_game.json"))

    # 3. List replays
    list_res = http_get(f"{base_url}/api/replays")
    assert any(r["filename"] == "auto_test_game.json" for r in list_res["replays"])

    # 4. Fetch the specific replay file
    replay_data = http_get(f"{base_url}/api/replay/auto_test_game.json")
    assert replay_data["seed"] == 999
    assert len(replay_data["frames"]) > 1


def test_visualizer_has_no_forbidden_imports():
    """Verify that visualizer files have no torch or yaml dependencies."""
    for mod_name, mod in sys.modules.items():
        if mod_name.startswith("icecream.visualizer"):
            mod_dict = getattr(mod, "__dict__", {})
            assert "torch" not in mod_dict, f"Visualizer module {mod_name} imports torch!"
            assert "yaml" not in mod_dict, f"Visualizer module {mod_name} imports yaml!"
