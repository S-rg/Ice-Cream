#!/usr/bin/env python3
"""Launcher script for the Ice Cream Live Play and Replay Visualizer."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure local packages are importable if running directly
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "game" / "src"))

from icecream.visualizer.server import start_server


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch Ice Cream Live Play and Replay Visualizer"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    parser.add_argument(
        "--saved-dir",
        type=Path,
        default=ROOT / "saved_games",
        help="Path to saved games directory (default: ./saved_games)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Do not automatically open browser",
    )
    args = parser.parse_args()

    server = start_server(
        host=args.host,
        port=args.port,
        saved_games_dir=args.saved_dir,
        open_browser=not args.no_browser,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutdown signal received. Stopping server...")
        server.server_close()


if __name__ == "__main__":
    main()
