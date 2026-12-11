"""Is this period different from before? Comparisons with honest uncertainty.

A weekly report sees 30-150 games, so most week-to-week movement is noise. Every
comparison here is against a *baseline* (by default the 90 days before the period)
and comes with a p-value; reports only call something an "emerging weakness" or an
"improvement" when the change is both sizeable and unlikely to be chance:

* counts of a mistake pattern  -> exact Poisson test of the period's count against the
  baseline rate scaled to the period's number of games;
* per-game means (accuracy, ACPL, blunders per game) -> Welch z-test;
* shares of games (time trouble) -> two-proportion z-test.

Many patterns are tested at once, so flags also require a minimum effect size and
count; this is a screening tool for a coach, not a publication.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any

import duckdb
import pandas as pd

from chesscoach.stats.filters import GameFilter

ALPHA = 0.05
MIN_RATIO = 1.25  # a pattern must be 25% more (or less) frequent to be flagged
MIN_COUNT = 5
MIN_GAMES = 10  # fewer games in a period: report numbers, flag nothing
BASELINE_DAYS = 90


@dataclass(frozen=True)
class Period:
    start: date
    end: date  # inclusive
    label: str

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    def baseline(self, days: int = BASELINE_DAYS) -> Period:
        return Period(self.start - timedelta(days=days), self.start - timedelta(days=1), "baseline")

    def filter(self, base: GameFilter | None = None) -> GameFilter:
        return replace(base or GameFilter(), start=self.start, end=self.end)


def week_of(day: date) -> Period:
    start = day - timedelta(days=day.weekday())
    iso = start.isocalendar()
    return Period(start, start + timedelta(days=6), f"{iso.year}-W{iso.week:02d}")


def month_of(day: date) -> Period:
    start = day.replace(day=1)
    nxt = (start + timedelta(days=32)).replace(day=1)
    return Period(start, nxt - timedelta(days=1), f"{start:%Y-%m}")


# --- tests ----------------------------------------------------------------------------


def poisson_two_sided(k: int, mu: float) -> float:
    """Exact two-sided Poisson p-value: P(X at least as extreme as k | mean mu)."""
    if mu <= 0:
        return 1.0 if k == 0 else 0.0

    def pmf(i: int) -> float:
        return math.exp(i * math.log(mu) - mu - math.lgamma(i + 1))

    observed = pmf(k)
    upper = int(mu + 12 * math.sqrt(mu) + 20 + k)
    # Sum the probability of every outcome no more likely than the observed one.
    p = sum(q for i in range(upper + 1) if (q := pmf(i)) <= observed * (1 + 1e-9))
    return min(1.0, p)


def welch(mean_a: float, sd_a: float, n_a: int, mean_b: float, sd_b: float, n_b: int) -> float:
    """Two-sided p-value for a difference in means (normal approximation)."""
    if n_a < 2 or n_b < 2:
        return 1.0
    se = math.sqrt(sd_a**2 / n_a + sd_b**2 / n_b)
    if se == 0 or math.isnan(se):
        return 1.0
    return math.erfc(abs(mean_a - mean_b) / se / math.sqrt(2))


def two_proportions(k_a: int, n_a: int, k_b: int, n_b: int) -> float:
    if n_a == 0 or n_b == 0:
        return 1.0
    pooled = (k_a + k_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if se == 0:
        return 1.0
    return math.erfc(abs(k_a / n_a - k_b / n_b) / se / math.sqrt(2))


# --- comparisons ----------------------------------------------------------------------


@dataclass(frozen=True)
class MetricChange:
    name: str
    period: float | None
    baseline: float | None
    p_value: float
    better_when: str  # 'higher' | 'lower'
    unit: str = ""  # 'share' for proportions

    @property
    def significant(self) -> bool:
        return self.p_value < ALPHA

    @property
    def verdict(self) -> str:
        if self.period is None or self.baseline is None or not self.significant:
            return "no clear change"
        up = self.period > self.baseline
        return "better" if up == (self.better_when == "higher") else "worse"


def per_game(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """One row per analysed game: score, accuracy, ACPL, errors, time trouble."""
    where, params = f.sql("g")
    return con.execute(
        f"""
        SELECT g.game_id, g.my_score, a.my_accuracy, a.my_acpl,
               count(*) FILTER (WHERE mf.is_mine AND mf.classification = 'blunder')
                   AS blunders,
               count(*) FILTER (
                   WHERE mf.is_mine AND mf.classification IN ('mistake', 'blunder')
               ) AS errors,
               coalesce(min(mf.clock_share) FILTER (WHERE mf.is_mine) < 0.1, false)
                   AS time_trouble,
               bool_or(mf.clock_share IS NOT NULL) AS timed
        FROM game_facts g
        JOIN game_accuracy a USING (game_id)
        JOIN move_facts mf USING (game_id)
        WHERE {where}
        GROUP BY ALL
        """,
        params,
    ).df()


def metric_changes(period: pd.DataFrame, baseline: pd.DataFrame) -> list[MetricChange]:
    out = []
    for column, name, better in (
        ("my_accuracy", "Accuracy", "higher"),
        ("my_acpl", "Average centipawn loss", "lower"),
        ("blunders", "Blunders per game", "lower"),
        ("errors", "Mistakes + blunders per game", "lower"),
        ("my_score", "Score", "higher"),
    ):
        a, b = period[column].dropna().astype(float), baseline[column].dropna().astype(float)
        p = 1.0
        if len(a) >= MIN_GAMES:
            p = welch(a.mean(), a.std(), len(a), b.mean(), b.std(), len(b))
        out.append(
            MetricChange(
                name,
                float(a.mean()) if len(a) else None,
                float(b.mean()) if len(b) else None,
                p,
                better,
                unit="share" if column == "my_score" else "",
            )
        )
    ta, tb = period[period["timed"]], baseline[baseline["timed"]]
    k_a, k_b = int(ta["time_trouble"].sum()), int(tb["time_trouble"].sum())
    out.append(
        MetricChange(
            "Games in time trouble",
            k_a / len(ta) if len(ta) else None,
            k_b / len(tb) if len(tb) else None,
            two_proportions(k_a, len(ta), k_b, len(tb)) if len(ta) >= MIN_GAMES else 1.0,
            "lower",
            unit="share",
        )
    )
    return out


@dataclass(frozen=True)
class PatternChange:
    tag: str
    count: int  # in the period
    per_100: float  # per 100 analysed games, period
    baseline_per_100: float
    expected: float  # count expected in the period at the baseline rate
    p_value: float

    @property
    def ratio(self) -> float:
        return self.per_100 / self.baseline_per_100 if self.baseline_per_100 else math.inf

    @property
    def emerging(self) -> bool:
        return self.p_value < ALPHA and self.ratio >= MIN_RATIO and self.count >= MIN_COUNT

    @property
    def improving(self) -> bool:
        return self.p_value < ALPHA and self.ratio <= 1 / MIN_RATIO and self.expected >= MIN_COUNT


def analysed_games(con: duckdb.DuckDBPyConnection, f: GameFilter) -> int:
    where, params = f.sql("g")
    sql = f"SELECT count(*) FROM game_facts g JOIN game_accuracy USING (game_id) WHERE {where}"
    return int(con.execute(sql, params).fetchall()[0][0])


def pattern_changes(
    con: duckdb.DuckDBPyConnection, period: GameFilter, baseline: GameFilter
) -> list[PatternChange]:
    """My mistakes and blunders by primary tag, period vs baseline, per analysed game."""
    counts: dict[str, dict[str, int]] = {}
    games: dict[str, int] = {}
    for key, f in (("p", period), ("b", baseline)):
        where, params = f.sql("g")
        rows = con.execute(
            f"""
            SELECT mf.primary_tag, count(*)
            FROM move_facts mf JOIN game_facts g USING (game_id)
            WHERE {where} AND mf.is_mine AND mf.primary_tag IS NOT NULL
              AND (mf.classification IN ('mistake', 'blunder') OR mf.missed_mate)
            GROUP BY 1
            """,
            params,
        ).fetchall()
        counts[key] = {str(t): int(n) for t, n in rows}
        games[key] = analysed_games(con, f)
    out = []
    for tag in sorted(set(counts["p"]) | set(counts["b"])):
        k = counts["p"].get(tag, 0)
        base_rate = counts["b"].get(tag, 0) / games["b"] if games["b"] else 0.0
        expected = base_rate * games["p"]
        testable = games["p"] >= MIN_GAMES and games["b"] >= MIN_GAMES
        out.append(
            PatternChange(
                tag=tag,
                count=k,
                per_100=100 * k / games["p"] if games["p"] else 0.0,
                baseline_per_100=100 * base_rate,
                expected=expected,
                p_value=poisson_two_sided(k, expected) if testable else 1.0,
            )
        )
    return sorted(out, key=lambda c: c.p_value)


def rating_changes(con: duckdb.DuckDBPyConnection, f: GameFilter) -> list[dict[str, Any]]:
    where, params = f.sql("g")
    rows = con.execute(
        f"""
        SELECT time_class, count(*) AS games,
               arg_min(my_pre_elo, end_time) AS start, arg_max(my_elo, end_time) AS finish
        FROM game_facts g WHERE {where} AND rated
        GROUP BY time_class ORDER BY games DESC
        """,
        params,
    ).fetchall()
    return [
        {"time_class": tc, "games": n, "start": int(s), "end": int(e), "change": int(e) - int(s)}
        for tc, n, s, e in rows
        if s is not None and e is not None
    ]
