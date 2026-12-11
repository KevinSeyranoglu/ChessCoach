"""Engine-based playing profile: accuracy, where errors happen, what kind they are.

Every measure is reported for me *and* for my opponents over the same games. The
opponents were matched to my rating, so they are the natural baseline: "I blunder
6.4% of moves" means little alone, "my opponents blunder 6.1%" makes it a finding.

Only games with complete engine analysis are included (``move_analysis`` /
``game_accuracy`` hold no partial games). Like ``queries``, each function takes a
read-only connection and a GameFilter and returns a DataFrame.
"""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from chesscoach.stats.filters import GameFilter

WINNING = 80.0  # win% treated as "winning" (about +3.8 pawns)
LOSING = 100.0 - WINNING
OPENING_PLY = 20  # "after the opening" = after move 10
ERRORS = "('mistake', 'blunder')"

_WHO = "CASE WHEN mf.is_mine THEN 'me' ELSE 'opponent' END"


def _df(con: duckdb.DuckDBPyConnection, sql: str, params: dict[str, Any]) -> pd.DataFrame:
    return con.execute(sql, params).df()


def accuracy_summary(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """Per time class (plus 'all'): game accuracy, ACPL and errors per game, me vs opponent."""
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        WITH per_game AS (
            SELECT g.game_id, g.time_class, a.my_accuracy, a.opp_accuracy,
                   a.my_acpl, a.opp_acpl,
                   count(*) FILTER (WHERE mf.is_mine AND mf.classification = 'blunder')
                       AS my_blunders,
                   count(*) FILTER (WHERE NOT mf.is_mine AND mf.classification = 'blunder')
                       AS opp_blunders,
                   count(*) FILTER (WHERE mf.is_mine AND mf.classification = 'mistake')
                       AS my_mistakes,
                   count(*) FILTER (WHERE NOT mf.is_mine AND mf.classification = 'mistake')
                       AS opp_mistakes,
                   count(*) FILTER (WHERE mf.is_mine AND mf.classification = 'inaccuracy')
                       AS my_inaccuracies,
                   count(*) FILTER (WHERE NOT mf.is_mine AND mf.classification = 'inaccuracy')
                       AS opp_inaccuracies
            FROM game_facts g
            JOIN game_accuracy a USING (game_id)
            JOIN move_facts mf USING (game_id)
            WHERE {where}
            GROUP BY ALL
        )
        SELECT coalesce(time_class, 'all') AS time_class,
               count(*)                    AS games,
               avg(my_accuracy)            AS my_accuracy,
               avg(opp_accuracy)           AS opp_accuracy,
               avg(my_acpl)                AS my_acpl,
               avg(opp_acpl)               AS opp_acpl,
               avg(my_blunders)            AS my_blunders,
               avg(opp_blunders)           AS opp_blunders,
               avg(my_mistakes)            AS my_mistakes,
               avg(opp_mistakes)           AS opp_mistakes,
               avg(my_inaccuracies)        AS my_inaccuracies,
               avg(opp_inaccuracies)       AS opp_inaccuracies
        FROM per_game
        GROUP BY ROLLUP (time_class)
        ORDER BY time_class IS NULL, games DESC
        """,
        params,
    )


def accuracy_trend(
    con: duckdb.DuckDBPyConnection, f: GameFilter, min_games: int = 20
) -> pd.DataFrame:
    """Monthly average game accuracy, me vs opponents."""
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        SELECT g.month, count(*) AS games,
               avg(a.my_accuracy) AS my_accuracy, avg(a.opp_accuracy) AS opp_accuracy,
               avg(a.my_acpl) AS my_acpl, avg(a.opp_acpl) AS opp_acpl
        FROM game_facts g JOIN game_accuracy a USING (game_id)
        WHERE {where}
        GROUP BY g.month HAVING count(*) >= $min_games
        ORDER BY g.month
        """,
        {**params, "min_games": min_games},
    )


def errors_by_phase(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """Mistake and blunder rates per 100 moves in each game phase."""
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        SELECT mf.phase, {_WHO} AS who, count(*) AS moves,
               100.0 * count(*) FILTER (WHERE mf.classification IN {ERRORS}) / count(*)
                   AS errors_per_100,
               100.0 * count(*) FILTER (WHERE mf.classification = 'blunder') / count(*)
                   AS blunders_per_100,
               avg(mf.accuracy) AS move_accuracy
        FROM move_facts mf JOIN game_facts g USING (game_id)
        WHERE {where}
        GROUP BY mf.phase, who
        ORDER BY list_position(['opening', 'middlegame', 'endgame'], mf.phase), who
        """,
        params,
    )


_CLOCK_BUCKET = """
    CASE WHEN mf.clock_share >= 0.5 THEN '1. over 50%'
         WHEN mf.clock_share >= 0.25 THEN '2. 25-50%'
         WHEN mf.clock_share >= 0.1 THEN '3. 10-25%'
         ELSE '4. under 10%' END
"""


def errors_by_clock(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """Error rates by the mover's remaining clock (share of base time) before the move."""
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        SELECT {_CLOCK_BUCKET} AS clock_left, {_WHO} AS who, count(*) AS moves,
               100.0 * count(*) FILTER (WHERE mf.classification IN {ERRORS}) / count(*)
                   AS errors_per_100,
               100.0 * count(*) FILTER (WHERE mf.classification = 'blunder') / count(*)
                   AS blunders_per_100
        FROM move_facts mf JOIN game_facts g USING (game_id)
        WHERE {where} AND mf.clock_share IS NOT NULL
        GROUP BY ALL ORDER BY clock_left, who
        """,
        params,
    )


_THINK_BUCKET = """
    CASE WHEN mf.time_spent_s / mf.base_s < 0.01 THEN '1. under 1%'
         WHEN mf.time_spent_s / mf.base_s < 0.03 THEN '2. 1-3%'
         WHEN mf.time_spent_s / mf.base_s < 0.10 THEN '3. 3-10%'
         ELSE '4. over 10%' END
"""


def errors_by_think_time(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """Error rates by time spent on the move (share of base time), outside time trouble.

    Moves made with under 10% of the clock left are excluded so that "moved fast"
    means a choice, not a necessity. The opening is excluded too (book moves are
    fast and accurate, which would flatter fast play).
    """
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        SELECT {_THINK_BUCKET} AS think_time, {_WHO} AS who, count(*) AS moves,
               100.0 * count(*) FILTER (WHERE mf.classification IN {ERRORS}) / count(*)
                   AS errors_per_100,
               100.0 * count(*) FILTER (WHERE mf.classification = 'blunder') / count(*)
                   AS blunders_per_100
        FROM move_facts mf JOIN game_facts g USING (game_id)
        WHERE {where} AND mf.base_s > 0 AND mf.time_spent_s IS NOT NULL
          AND mf.clock_share >= 0.1 AND mf.phase <> 'opening'
        GROUP BY ALL ORDER BY think_time, who
        """,
        params,
    )


def conversion(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """How often a winning position is converted, and a losing one saved.

    'winning' = the side had at least WINNING win% on one of its own moves.
    Score is from that side's point of view (1 win, 0.5 draw, 0 loss).
    """
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        WITH sides AS (
            SELECT g.game_id, mf.is_mine,
                   max(mf.win_before) AS best, min(mf.win_before) AS worst,
                   CASE WHEN mf.is_mine THEN g.my_score ELSE 1 - g.my_score END AS score
            FROM move_facts mf JOIN game_facts g USING (game_id)
            WHERE {where}
            GROUP BY ALL
        )
        SELECT situation, who, count(*) AS games, avg(score) AS score,
               avg((score = 1)::INT)   AS won,
               avg((score = 0.5)::INT) AS drawn,
               avg((score = 0)::INT)   AS lost
        FROM (
            SELECT 'was winning' AS situation,
                   CASE WHEN is_mine THEN 'me' ELSE 'opponent' END AS who, score
            FROM sides WHERE best >= {WINNING}
            UNION ALL
            SELECT 'was losing',
                   CASE WHEN is_mine THEN 'me' ELSE 'opponent' END, score
            FROM sides WHERE worst <= {LOSING}
        )
        GROUP BY ALL ORDER BY situation DESC, who
        """,
        params,
    )


def weaknesses(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """Mistake patterns ranked by impact, me vs opponents.

    Counts mistakes and blunders (and missed mates) by primary tag:
    * per_100_games     how often it happens;
    * win_pct_per_game  average win% it costs per game (frequency x severity);
    * decided_losses    lost games whose single worst move had this tag;
    * vs_opponents      my rate divided by my opponents' rate (>1 = worse than peers).
    """
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        WITH scope AS (
            SELECT g.game_id, g.my_outcome FROM game_facts g
            WHERE {where} AND g.game_id IN (SELECT game_id FROM game_accuracy)
        ), errs AS (
            SELECT mf.game_id, mf.ply, mf.is_mine, mf.primary_tag AS tag, mf.win_loss
            FROM move_facts mf JOIN scope USING (game_id)
            WHERE mf.classification IN {ERRORS} OR mf.missed_mate
        ), worst AS (
            SELECT mf.game_id, arg_max(mf.primary_tag, mf.win_loss) AS tag
            FROM move_facts mf JOIN scope s USING (game_id)
            WHERE mf.is_mine AND s.my_outcome = 'loss'
            GROUP BY mf.game_id
        ), n AS (SELECT count(*) AS games FROM scope)
        SELECT e.tag,
               100.0 * count(*) FILTER (WHERE e.is_mine) / any_value(n.games)
                   AS per_100_games,
               100.0 * count(*) FILTER (WHERE NOT e.is_mine) / any_value(n.games)
                   AS opp_per_100_games,
               avg(e.win_loss) FILTER (WHERE e.is_mine) AS avg_win_pct_lost,
               sum(e.win_loss) FILTER (WHERE e.is_mine) / any_value(n.games)
                   AS win_pct_per_game,
               (SELECT count(*) FROM worst w WHERE w.tag = e.tag) AS decided_losses,
               count(*) FILTER (WHERE e.is_mine)
                   / nullif(count(*) FILTER (WHERE NOT e.is_mine), 0) AS vs_opponents
        FROM errs e, n
        WHERE e.tag IS NOT NULL
        GROUP BY e.tag
        ORDER BY win_pct_per_game DESC NULLS LAST
        """,
        params,
    )


def opening_outcomes(
    con: duckdb.DuckDBPyConnection, f: GameFilter, min_games: int = 30
) -> pd.DataFrame:
    """Per opening family: score, my win% after move 10, and opening-phase accuracy.

    The win% after move 10 separates "this opening leaves me worse" from "I get a
    fine position and lose it later".
    """
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        WITH after_opening AS (
            SELECT game_id,
                   CASE WHEN is_mine THEN win_after ELSE 100 - win_after END AS my_win
            FROM move_facts WHERE ply = {OPENING_PLY}
        ), opening_moves AS (
            SELECT game_id, avg(accuracy) AS acc FROM move_facts
            WHERE is_mine AND ply <= {OPENING_PLY} GROUP BY game_id
        )
        SELECT g.opening_family, g.my_color AS color, count(*) AS games,
               avg(g.my_score)        AS score,
               avg(g.expected_score)  AS expected,
               avg(ao.my_win)         AS win_pct_after_10,
               avg(om.acc)            AS opening_move_accuracy
        FROM game_facts g
        JOIN after_opening ao USING (game_id)
        JOIN opening_moves om USING (game_id)
        WHERE {where} AND g.opening_family IS NOT NULL
        GROUP BY ALL HAVING count(*) >= $min_games
        ORDER BY games DESC
        """,
        {**params, "min_games": min_games},
    )
