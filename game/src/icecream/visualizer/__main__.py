"""Entrypoint for `python -m icecream.visualizer`."""

from __future__ import annotations

import argparse
from pathlib import Path
from icecream.visualizer.server import start_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Ice Cream Game Visualizer & Replay Viewer")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    parser.add_argument(
        "--saved-dir",
        type=Path,
        default=Path.cwd() / "saved_games",
        help="Directory storing saved replays (default: ./saved_games)",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        default=False,
        help="Automatically open web browser",
    )
    args = parser.parse_args()

    server = start_server(
        host=args.host,
        port=args.port,
        saved_games_dir=args.saved_dir,
        open_browser=args.open_browser,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Ice Cream Visualizer server...")
        server.server_close()


if __name__ == "__main__":
    main()
