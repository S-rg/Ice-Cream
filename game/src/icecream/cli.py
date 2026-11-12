"""Terminal CLI for playing Ice Cream against bots."""

from __future__ import annotations

import argparse
import sys
import numpy as np

from icecream._core.actions import ActionLayout
from icecream._core.cards import card_to_str
from icecream._core.config import RuleConfig
from icecream._core.engine import Game
from icecream._core.phases import Phase
from icecream.players import HeuristicPlayer, Player, RandomPlayer


class HumanCLIPlayer:
    """Player that prompts a human via stdin/stdout."""

    def __init__(self, layout: ActionLayout) -> None:
        self.layout = layout

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        self.seat = seat
        self.rules = rules

    def observe(self, event) -> None:
        pass

    def act(self, infoset, mask: np.ndarray) -> int:
        print(f"\n--- YOUR TURN (Seat {self.seat}) | Phase: {Phase(infoset.phase).name} ---")
        print("Your Grid (what you know):")
        s_count = self.rules.max_slots
        row1 = [card_to_str(infoset.known[0, s]) for s in range(min(2, s_count))]
        row2 = [card_to_str(infoset.known[0, s]) for s in range(2, min(4, s_count))]
        print(f"  [Top]    {' '.join(row1)}")
        print(f"  [Bottom] {' '.join(row2)}")
        if s_count > 4:
            row3 = [card_to_str(infoset.known[0, s]) for s in range(4, s_count)]
            print(f"  [Extra]  {' '.join(row3)}")

        print(f"Drawn card: {card_to_str(infoset.drawn)}")
        print(f"Discard top: {card_to_str(infoset.discard_top)}")
        print(f"Draw pile size: {infoset.draw_pile_size}")

        legal_acts = np.flatnonzero(mask)
        print("\nLegal Actions:")
        for idx, act in enumerate(legal_acts):
            name, detail = self.layout.decode_action(act)
            detail_str = f" {detail}" if detail else ""
            print(f"  [{idx}] {name}{detail_str} (action_id={act})")

        while True:
            try:
                choice = input("Enter choice index: ").strip()
                choice_idx = int(choice)
                if 0 <= choice_idx < len(legal_acts):
                    return int(legal_acts[choice_idx])
                print("Invalid index, try again.")
            except (ValueError, KeyboardInterrupt, EOFError):
                print("Exiting...")
                sys.exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ice Cream Card Game CLI")
    parser.add_argument("--bot", choices=["heuristic", "random"], default="heuristic")
    parser.add_argument("--players", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rules = RuleConfig(num_players=args.players)
    layout = ActionLayout(rules.num_players, rules.max_slots)

    human = HumanCLIPlayer(layout)
    bots: list[Player] = [
        HeuristicPlayer() if args.bot == "heuristic" else RandomPlayer()
        for _ in range(args.players - 1)
    ]
    players = [human] + bots

    for s, p in enumerate(players):
        p.reset(s, rules, args.seed + s)

    game = Game(rules)
    game.reset(args.seed)

    print("========================================")
    print("Welcome to Ice Cream!")
    print(f"Playing with {rules.num_players} players against {args.bot} bot(s).")
    print("Lowest score wins. King = -1, Ace = 1 ... Queen = 12")
    print("========================================")

    step_count = 0
    while not game.is_terminal:
        curr = game.current_player
        mask = game.legal_mask()
        info = game.infoset(curr)

        if curr != 0:
            print(f"\n[Bot Player {curr} acting in phase {Phase(info.phase).name}...]")

        action = players[curr].act(info, mask)
        name, detail = layout.decode_action(action)
        if curr != 0:
            print(f"Bot {curr} took action: {name} {detail}")

        res = game.step(action)
        for ev in res.events:
            if ev.event_type in ("discard", "replace", "swap", "match_success", "stop_called"):
                print(f"  -> Public Event: {ev}")

        step_count += 1

    scores = game.returns()
    print("\n================ GAME OVER ================")
    print("Final Scores:")
    for p, score in enumerate(scores):
        tag = "(YOU)" if p == 0 else f"(Bot {p})"
        print(f"  Player {p} {tag}: {score:.0f} pts")
    winner = int(np.argmin(scores))
    if winner == 0:
        print("\n🎉 YOU WIN! 🎉")
    else:
        print(f"\nBot {winner} wins!")


if __name__ == "__main__":
    main()
