"""Text observation view rendering an InfoSet as natural language for LLM agents."""

from __future__ import annotations

from icecream import InfoSet, Phase, card_to_str
from icecream_rl.obs.registry import register_obs_view


@register_obs_view("text")
def view_text(data: InfoSet | list[InfoSet]) -> str | list[str]:
    """Render InfoSet into descriptive English text prompt."""

    def _render(info: InfoSet) -> str:
        lines = [
            f"Game State (Seat {info.seat}, {info.num_players} players):",
            f"Phase: {Phase(info.phase).name}",
            f"Turn: {info.turn} (turns left: {info.turns_left})",
            f"Drawn Card: {card_to_str(info.drawn)}",
            f"Top Discard Card: {card_to_str(info.discard_top)}",
            f"Cards in Draw Pile: {info.draw_pile_size}",
            "Your Known Grid:",
        ]
        s_count = info.max_slots
        grid_cards = [card_to_str(info.known[0, s]) for s in range(s_count)]
        lines.append(f"  Slots: {' '.join(grid_cards)}")

        for o in range(1, info.num_players):
            opp_cards = [card_to_str(info.known[o, s]) for s in range(s_count)]
            lines.append(f"Opponent {o} Known Slots: {' '.join(opp_cards)}")

        pen = info.penalty_points
        if pen is not None and pen.any():
            lines.append(
                "Penalty Points (you first): " + " ".join(str(int(v)) for v in pen)
            )
        lines.append(
            f"Expected Your Score: {info.expected_score(0):.1f} (lower is better, K=-1)"
        )
        return "\n".join(lines)

    if isinstance(data, list):
        return [_render(info) for info in data]
    return _render(data)
