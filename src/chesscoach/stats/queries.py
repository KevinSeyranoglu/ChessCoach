"""Statistics queries. Each takes a read-only connection and a GameFilter and
returns a pandas DataFrame (or a dict for single-row summaries).

All rating comparisons use reconstructed *pre-game* ratings from ``game_facts``.
"""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from chesscoach.stats.filters import GameFilter
from chesscoach.stats.metrics import (
    DIFF_BUCKET_MAX,
    DIFF_BUCKET_MIN,
    DIFF_BUCKET_WIDTH,
    add_intervals,
)

_RESULTS = """
    count(*)                                   AS games,
    count(*) FILTER (WHERE my_outcome = 'win')  AS wins,
    count(*) FILTER (WHERE my_outcome = 'draw') AS draws,
    count(*) FILTER (WHERE my_outcome = 'loss') AS losses,
    avg(my_score)                              AS score,
    avg(expected_score)                        AS expected
"""

# Grouping expressions over game_facts, by public dimension name.
DIMENSIONS: dict[str, str] = {
    "time_class": "time_class",
    "color": "my_color",
    "rating_diff": (
        f"least(greatest(floor(rating_diff / {DIFF_BUCKET_WIDTH}) * {DIFF_BUCKET_WIDTH}, "
        f"{DIFF_BUCKET_MIN}), {DIFF_BUCKET_MAX})"
        "::INTEGER"
    ),
    "opening_family": "opening_family",
    "end_reason": "end_reason",
    "month": "month",
}


def _df(con: duckdb.DuckDBPyConnection, sql: str, params: dict[str, Any]) -> pd.DataFrame:
    return con.execute(sql, params).df()


def summary(con: duckdb.DuckDBPyConnection, f: GameFilter) -> dict[str, Any]:
    where, params = f.sql()
    df = _df(
        con,
        f"""
        SELECT {_RESULTS},
               avg(move_count)  AS avg_moves,
               avg(opp_pre_elo) AS avg_opp_elo
        FROM game_facts WHERE {where}
        """,
        params,
    )
    if not df.iloc[0]["games"]:
        return {str(k): v for k, v in df.iloc[0].items()}
    return {str(k): v for k, v in add_intervals(df).iloc[0].items()}


def results_by(
    con: duckdb.DuckDBPyConnection, f: GameFilter, dimension: str, min_games: int = 1
) -> pd.DataFrame:
    """W/D/L, score, expected score and 95% CI per value of ``dimension``."""
    expr = DIMENSIONS[dimension]
    where, params = f.sql()
    df = _df(
        con,
        f"""
        SELECT {expr} AS key, {_RESULTS}
        FROM game_facts WHERE {where}
        GROUP BY key HAVING count(*) >= $min_games
        ORDER BY key
        """,
        {**params, "min_games": min_games},
    )
    return add_intervals(df) if len(df) else df


def rating_history(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """End-of-day rating per time class (rated games only)."""
    where, params = f.sql()
    return _df(
        con,
        f"""
        SELECT time_class, CAST(end_time AS DATE) AS day,
               arg_max(my_elo, end_time) AS rating, count(*) AS games
        FROM game_facts WHERE {where} AND rated
        GROUP BY ALL ORDER BY day, time_class
        """,
        params,
    )


def current_ratings(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """Latest rating per time class within the filter, and the change across it."""
    where, params = f.sql()
    return _df(
        con,
        f"""
        SELECT time_class,
               arg_max(my_elo, end_time)     AS rating,
               arg_min(my_pre_elo, end_time) AS start_rating,
               count(*)                      AS games
        FROM game_facts WHERE {where} AND rated
        GROUP BY time_class ORDER BY games DESC
        """,
        params,
    )


def end_reasons(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """How games are decided, split by my outcome."""
    where, params = f.sql()
    return _df(
        con,
        f"""
        SELECT my_outcome, end_reason, count(*) AS games
        FROM game_facts WHERE {where}
        GROUP BY ALL ORDER BY my_outcome, games DESC
        """,
        params,
    )


def game_length(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    where, params = f.sql()
    return _df(
        con,
        f"""
        SELECT time_class, my_outcome,
               count(*)                         AS games,
               avg(move_count)                  AS avg_moves,
               median(duration_s)               AS median_duration_s
        FROM game_facts WHERE {where}
        GROUP BY ALL ORDER BY time_class, my_outcome
        """,
        params,
    )


def time_by_phase(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """My average thinking time per move by phase, absolute and as a share of base time."""
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        SELECT g.time_class, m.phase,
               count(*)                         AS moves,
               avg(m.time_spent_s)              AS avg_seconds,
               avg(m.time_spent_s / g.base_s)   AS avg_share_of_base
        FROM moves m JOIN game_facts g USING (game_id)
        WHERE {where} AND m.is_mine AND g.base_s > 0 AND m.time_spent_s IS NOT NULL
        GROUP BY ALL ORDER BY g.time_class, m.phase
        """,
        params,
    )


def filter_options(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Value ranges for building filter widgets."""
    bounds = con.execute(
        """
        SELECT min(end_time)::DATE, max(end_time)::DATE,
               min(opp_pre_elo), max(opp_pre_elo)
        FROM game_facts WHERE is_standard AND my_outcome <> 'aborted'
        """
    ).fetchall()[0]
    classes = [
        r[0]
        for r in con.execute(
            """
            SELECT time_class FROM game_facts WHERE is_standard
            GROUP BY 1 ORDER BY count(*) DESC
            """
        ).fetchall()
    ]
    families = [
        r[0]
        for r in con.execute(
            """
            SELECT opening_family FROM game_facts
            WHERE is_standard AND opening_family IS NOT NULL
            GROUP BY 1 ORDER BY count(*) DESC
            """
        ).fetchall()
    ]
    return {
        "first_day": bounds[0],
        "last_day": bounds[1],
        "opp_elo_min": bounds[2],
        "opp_elo_max": bounds[3],
        "time_classes": classes,
        "opening_families": families,
    }
