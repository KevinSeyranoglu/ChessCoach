"""Evaluation arithmetic: perspective, win probability, move quality.

This module is the reference implementation; ``derive.py`` computes the same
quantities in SQL over the whole database, and the tests check they agree.

Conventions
-----------
* Engine scores are stored from the **side to move's** point of view, exactly as
  UCI reports them: ``cp`` in centipawns or ``mate`` in moves (positive = the side
  to move mates). ``mate == 0`` means the side to move is checkmated.
* A move is judged from the **mover's** point of view:
  - before = eval of the position before the move (side to move = mover);
  - after  = eval of the position after it (side to move = opponent), negated.
* Win probability uses the Lichess logistic model on centipawns clamped to
  ±1000; mate scores map to 100% / 0%. Judging moves by lost win probability
  (rather than raw centipawns) makes "+12 → +9" harmless and "+1 → -2" serious,
  and handles mate scores without arbitrary large numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from chesscoach.config import ClassificationConfig

WIN_K = 0.00368208  # Lichess winning-chances coefficient
CP_CLAMP = 1000
# Lichess per-move accuracy curve on win-probability loss (percentage points).
ACC_A, ACC_B, ACC_C = 103.1668, 0.04354, 3.1669

CATEGORIES = ("best", "excellent", "good", "inaccuracy", "mistake", "blunder")


@dataclass(frozen=True)
class Eval:
    """An engine score from the side to move's point of view."""

    cp: int | None = None
    mate: int | None = None

    def __post_init__(self) -> None:
        if (self.cp is None) == (self.mate is None):
            raise ValueError("exactly one of cp and mate must be set")


def win_percent(e: Eval) -> float:
    """Winning chances (0-100) for the side to move."""
    if e.mate is not None:
        return 100.0 if e.mate > 0 else 0.0  # mate == 0: already checkmated
    assert e.cp is not None
    cp = max(-CP_CLAMP, min(CP_CLAMP, e.cp))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-WIN_K * cp)) - 1.0)


def clamped_cp(e: Eval) -> int:
    """Centipawns for the side to move, mates mapped to ±CP_CLAMP."""
    if e.mate is not None:
        return CP_CLAMP if e.mate > 0 else -CP_CLAMP
    assert e.cp is not None
    return max(-CP_CLAMP, min(CP_CLAMP, e.cp))


def move_accuracy(win_loss: float) -> float:
    """Lichess per-move accuracy (0-100) from win-probability loss."""
    return max(0.0, min(100.0, ACC_A * math.exp(-ACC_B * win_loss) - ACC_C))


def classify(win_loss: float, played_best: bool, t: ClassificationConfig) -> str:
    if played_best:
        return "best"
    if win_loss <= t.excellent:
        return "excellent"
    if win_loss <= t.good:
        return "good"
    if win_loss <= t.inaccuracy:
        return "inaccuracy"
    if win_loss <= t.mistake:
        return "mistake"
    return "blunder"


@dataclass(frozen=True)
class MoveQuality:
    win_before: float
    win_after: float
    win_loss: float
    cp_before: int
    cp_after: int
    cp_loss: int
    accuracy: float
    classification: str


def assess_move(
    before: Eval, after: Eval, played_best: bool, t: ClassificationConfig
) -> MoveQuality:
    """Quality of a move, given evals of the positions before and after it.

    Delivering checkmate always counts as best, even when the engine's top line
    happened to be a different mate.
    """
    played_best = played_best or after.mate == 0
    win_before = win_percent(before)
    win_after = 100.0 - win_percent(after)
    # A searched reply can look slightly better than the previous search promised.
    win_loss = max(0.0, win_before - win_after)
    cp_before = clamped_cp(before)
    cp_after = -clamped_cp(after)
    return MoveQuality(
        win_before=win_before,
        win_after=win_after,
        win_loss=win_loss,
        cp_before=cp_before,
        cp_after=cp_after,
        cp_loss=max(0, cp_before - cp_after),
        accuracy=move_accuracy(win_loss),
        classification=classify(win_loss, played_best, t),
    )
