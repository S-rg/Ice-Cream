"""Evaluation: playing games, seat-rotated matches, tournaments, ratings, exploitability."""

from tabletop_rl.arena.play import EvalResult, GameRecord, evaluate, head_to_head, play_game

__all__ = ["play_game", "evaluate", "head_to_head", "EvalResult", "GameRecord"]
