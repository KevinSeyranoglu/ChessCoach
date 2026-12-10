"""Small, pure statistical helpers (tested independently of the database)."""

from __future__ import annotations

import math

import pandas as pd

Z95 = 1.959963984540054
# Rating-difference buckets. Chess.com pairs players closely (on the real data ~96% of
# games are within ±35 points), so buckets are narrow and clamped at the ends.
DIFF_BUCKET_WIDTH = 10
DIFF_BUCKET_MIN = -50
DIFF_BUCKET_MAX = 40


def expected_score(my_elo: float, opp_elo: float) -> float:
    """Elo expected score for the first player."""
    return 1.0 / (1.0 + float(10.0 ** ((opp_elo - my_elo) / 400.0)))


def wilson_interval(score: float, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a mean score in [0, 1].

    Draws count as half a point, which treats the score as a binomial proportion —
    slightly conservative (draws reduce variance), and standard practice for
    chess results.
    """
    if n <= 0:
        return (math.nan, math.nan)
    denom = 1 + z * z / n
    centre = (score + z * z / (2 * n)) / denom
    half = z * math.sqrt(score * (1 - score) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def add_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """Add ci_low/ci_high (95% Wilson) and over_expected to a results frame."""
    out = df.copy()
    bounds = [
        wilson_interval(float(s), int(n)) for s, n in zip(out["score"], out["games"], strict=True)
    ]
    out["ci_low"] = [b[0] for b in bounds]
    out["ci_high"] = [b[1] for b in bounds]
    out["over_expected"] = out["score"] - out["expected"]
    return out


def diff_bucket_label(lower: int) -> str:
    """Label for a rating-difference bucket (opponent minus me)."""
    if lower <= DIFF_BUCKET_MIN:
        return f"< {DIFF_BUCKET_MIN + DIFF_BUCKET_WIDTH:+d}"
    if lower >= DIFF_BUCKET_MAX:
        return f"≥ {DIFF_BUCKET_MAX:+d}"
    return f"{lower:+d} to {lower + DIFF_BUCKET_WIDTH:+d}"
