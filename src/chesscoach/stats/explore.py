"""Game-level queries for the explorer: search, one game's moves, example positions."""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from chesscoach.patterns.tags import ONLY_MOVE_MARGIN
from chesscoach.stats.filters import GameFilter

OUTCOMES = ("win", "draw", "loss")


def game_list(
    con: duckdb.DuckDBPyConnection,
    f: GameFilter,
    search: str = "",
    outcomes: tuple[str, ...] = OUTCOMES,
    analysed_only: bool = False,
    limit: int = 500,
) -> pd.DataFrame:
    """Most recent games first. ``search`` matches opponent or opening (case-insensitive)."""
    where, params = f.sql("g")
    analysed = "AND a.game_id IS NOT NULL" if analysed_only else ""
    return con.execute(
        f"""
        WITH errs AS (
            SELECT game_id,
                   count(*) FILTER (WHERE is_mine AND classification = 'blunder')
                       AS my_blunders,
                   count(*) FILTER (WHERE NOT is_mine AND classification = 'blunder')
                       AS opp_blunders
            FROM move_analysis GROUP BY game_id
        )
        SELECT g.game_id, g.end_time, g.time_class, g.time_control, g.my_color,
               g.opponent, g.my_pre_elo, g.opp_pre_elo, g.my_outcome, g.end_reason,
               g.opening_name, g.move_count, a.my_accuracy, a.opp_accuracy,
               e.my_blunders, e.opp_blunders, g.url
        FROM game_facts g
        LEFT JOIN game_accuracy a USING (game_id)
        LEFT JOIN errs e USING (game_id)
        WHERE {where} {analysed}
          AND list_contains($outcomes, g.my_outcome)
          AND ($search = '' OR g.opponent ILIKE $pattern
               OR coalesce(g.opening_name, '') ILIKE $pattern)
        ORDER BY g.end_time DESC
        LIMIT $limit
        """,
        {
            **params,
            "outcomes": list(outcomes),
            "search": search,
            "pattern": f"%{search}%",
            "limit": limit,
        },
    ).df()


def game_header(con: duckdb.DuckDBPyConnection, game_id: str) -> dict[str, Any] | None:
    df = con.execute(
        """
        SELECT g.* EXCLUDE (my_accuracy, opp_accuracy),
               g.my_accuracy  AS chesscom_my_accuracy,   -- when Chess.com computed it
               g.opp_accuracy AS chesscom_opp_accuracy,
               a.my_accuracy, a.opp_accuracy, a.my_acpl, a.opp_acpl  -- ours (Lichess formula)
        FROM game_facts g LEFT JOIN game_accuracy a USING (game_id)
        WHERE g.game_id = ?
        """,
        [game_id],
    ).df()
    if not len(df):
        return None
    return {str(k): v for k, v in df.iloc[0].items()}


def game_moves(con: duckdb.DuckDBPyConnection, game_id: str) -> pd.DataFrame:
    """Every move with positions, clocks and (when analysed) engine judgement and tags.

    ``white_win`` is White's win% after the move — the eval graph's y-value.
    """
    return con.execute(
        """
        SELECT mv.ply, (mv.ply + 1) // 2 AS move_number, mv.color, mv.is_mine, mv.san,
               mv.uci, mv.clock_s, mv.time_spent_s, mv.phase,
               pb.epd AS epd_before, pa.epd AS epd_after,
               mf.classification, mf.win_before, mf.win_after, mf.win_loss, mf.accuracy,
               mf.cp_after, mf.mate_after, mf.best_move, mf.best_line, mf.reply_move,
               mf.missed_mate, mf.tags, mf.primary_tag,
               CASE WHEN mv.color = 'white' THEN mf.win_after
                    ELSE 100 - mf.win_after END AS white_win
        FROM moves mv
        JOIN positions pb ON pb.position_key = mv.position_before
        JOIN positions pa ON pa.position_key = mv.position_after
        LEFT JOIN move_facts mf USING (game_id, ply)
        WHERE mv.game_id = ?
        ORDER BY mv.ply
        """,
        [game_id],
    ).df()


def tag_examples(
    con: duckdb.DuckDBPyConnection, f: GameFilter, tag: str, limit: int = 25
) -> pd.DataFrame:
    """My most recent errors whose primary tag is ``tag``, worst first within a game."""
    where, params = f.sql("g")
    return con.execute(
        f"""
        SELECT g.game_id, g.end_time, g.time_class, g.opponent, g.my_outcome,
               (mf.ply + 1) // 2 AS move_number, mf.san, mf.best_line, mf.win_loss,
               mf.classification, g.url, p.epd AS epd_before
        FROM move_facts mf
        JOIN game_facts g USING (game_id)
        JOIN moves mv USING (game_id, ply)
        JOIN positions p ON p.position_key = mv.position_before
        WHERE {where} AND mf.is_mine AND mf.primary_tag = $tag
          AND (mf.classification IN ('mistake', 'blunder') OR mf.missed_mate)
        ORDER BY g.end_time DESC, mf.win_loss DESC
        LIMIT $limit
        """,
        {**params, "tag": tag, "limit": limit},
    ).df()


def training_positions(
    con: duckdb.DuckDBPyConnection,
    f: GameFilter,
    tag: str | None = None,
    phase: str | None = None,
    limit: int = 10,
) -> pd.DataFrame:
    """Puzzles from my own games: positions where I erred and one move clearly stood out.

    "Clearly" = the best move kept at least ONLY_MOVE_MARGIN more win% than the
    second-best, so the position has a single answer worth training. Most recent
    first; the solution is the engine's line from that position.
    """
    where, params = f.sql("g")
    return con.execute(
        f"""
        SELECT g.game_id, g.end_time, g.time_class, (mf.ply + 1) // 2 AS move_number,
               mf.color AS side_to_move, p.epd AS epd, mf.san AS played, mf.best_move,
               mf.best_line AS solution, mf.win_before, mf.win_loss, mf.primary_tag,
               mf.phase, g.url
        FROM move_facts mf
        JOIN game_facts g USING (game_id)
        JOIN moves mv USING (game_id, ply)
        JOIN positions p ON p.position_key = mv.position_before
        WHERE {where} AND mf.is_mine
          AND (mf.classification IN ('mistake', 'blunder') OR mf.missed_mate)
          AND mf.best_margin >= $margin
          AND ($tag IS NULL OR mf.primary_tag = $tag)
          AND ($phase IS NULL OR mf.phase = $phase)
        ORDER BY g.end_time DESC, mf.ply
        LIMIT $limit
        """,
        {**params, "tag": tag, "phase": phase, "limit": limit, "margin": ONLY_MOVE_MARGIN},
    ).df()
