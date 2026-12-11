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
from collections.abc import Sequence
from dataclasses import dataclass

from chesscoach.config import ClassificationConfig

WIN_K = 0.00368208  # Lichess winning-chances coefficient
CP_CLAMP = 1000
# Lichess per-move accuracy curve on win-probability loss (percentage points),
# plus the +1 "uncertainty bonus" Lichess adds for imperfect analysis.
ACC_A, ACC_B, ACC_C = 103.1668100711649, 0.04354415386753951, 3.166924740191411
ACC_BONUS = 1.0
# Lichess game accuracy: the evaluation assumed before move 1 when none is known
# (Lichess now uses the engine's own score of the start position), and the bounds
# for the volatility weights (standard deviation of win% over a sliding window).
INITIAL_CP = 15
WEIGHT_MIN, WEIGHT_MAX = 0.5, 12.0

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
    return max(0.0, min(100.0, ACC_A * math.exp(-ACC_B * win_loss) - ACC_C + ACC_BONUS))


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


def cp_win_percent(cp: int) -> float:
    """Win% for a White-POV centipawn score (clamped), as Lichess game accuracy uses."""
    return win_percent(Eval(cp=cp))


def game_accuracy(
    white_cps: Sequence[int], initial_cp: int = INITIAL_CP
) -> tuple[float | None, float | None]:
    """Lichess game accuracy for (White, Black) from a standard start position.

    ``white_cps`` holds the White-POV evaluation after each ply and ``initial_cp``
    the one before move 1, mates already mapped to ±CP_CLAMP. This follows
    lila's ``AccuracyPercent.gameAccuracy`` step for step.

    A plain mean of move accuracies flatters a player who makes many easy moves,
    so Lichess averages two things: a mean weighted by how volatile
    the position was around each move (standard deviation of win% over a sliding
    window), and a harmonic mean, which punishes a few very bad moves. None for a
    side without moves.
    """
    wins = [cp_win_percent(initial_cp)] + [cp_win_percent(cp) for cp in white_cps]
    window = max(2, min(8, len(white_cps) // 10))
    windows = [wins[:window]] * (min(window, len(wins)) - 2)
    windows += [wins[i : i + window] for i in range(max(1, len(wins) - window + 1))]
    weights = [max(WEIGHT_MIN, min(WEIGHT_MAX, _pstdev(w))) for w in windows]

    per_side: dict[bool, list[tuple[float, float]]] = {True: [], False: []}
    for i, weight in enumerate(weights[: len(white_cps)]):
        prev, nxt = wins[i], wins[i + 1]
        white = i % 2 == 0
        loss = prev - nxt if white else nxt - prev
        per_side[white].append((move_accuracy(max(0.0, loss)), weight))

    def side(moves: list[tuple[float, float]]) -> float | None:
        if not moves:
            return None
        weighted = sum(a * w for a, w in moves) / sum(w for _, w in moves)
        harmonic = len(moves) / sum(1.0 / max(1.0, a) for a, _ in moves)
        return (weighted + harmonic) / 2

    return side(per_side[True]), side(per_side[False])


def _pstdev(xs: Sequence[float]) -> float:
    mean = sum(xs) / len(xs)
    return math.sqrt(sum((x - mean) ** 2 for x in xs) / len(xs))
