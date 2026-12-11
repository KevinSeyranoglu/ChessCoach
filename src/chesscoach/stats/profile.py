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

from chesscoach.collect.fair_play import BANNED
from chesscoach.engine.scores import CATEGORIES as CLASSES
from chesscoach.stats.filters import GameFilter
from chesscoach.stats.metrics import add_intervals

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


# --- dashboard aggregates -----------------------------------------------------------

_RESULTS = """
    count(*)                                     AS games,
    count(*) FILTER (WHERE g.my_outcome = 'win')  AS wins,
    count(*) FILTER (WHERE g.my_outcome = 'draw') AS draws,
    count(*) FILTER (WHERE g.my_outcome = 'loss') AS losses,
    avg(g.my_score)                              AS score,
    avg(g.expected_score)                        AS expected
"""


def _with_intervals(df: pd.DataFrame) -> pd.DataFrame:
    return add_intervals(df) if len(df) else df


def quality_distribution(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """Share of moves in each classification, me vs opponents."""
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        SELECT {_WHO} AS who, mf.classification, count(*) AS moves,
               count(*) / sum(count(*)) OVER (PARTITION BY mf.is_mine) AS share
        FROM move_facts mf JOIN game_facts g USING (game_id)
        WHERE {where}
        GROUP BY mf.is_mine, mf.classification
        ORDER BY who, list_position({list(CLASSES)}, mf.classification)
        """,
        params,
    )


def accuracy_by_game(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """One row per analysed game in time order: accuracies and my error counts."""
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        SELECT g.game_id, g.end_time, g.time_class, g.my_outcome, g.my_score,
               a.my_accuracy, a.opp_accuracy, a.my_acpl, a.opp_acpl,
               count(*) FILTER (WHERE mf.is_mine AND mf.classification = 'blunder')
                   AS my_blunders,
               count(*) FILTER (WHERE mf.is_mine AND mf.classification IN {ERRORS})
                   AS my_errors,
               min(mf.clock_share) FILTER (WHERE mf.is_mine) AS my_min_clock
        FROM game_facts g
        JOIN game_accuracy a USING (game_id)
        JOIN move_facts mf USING (game_id)
        WHERE {where}
        GROUP BY ALL ORDER BY g.end_time
        """,
        params,
    )


def opening_lines(
    con: duckdb.DuckDBPyConnection, f: GameFilter, family: str, min_games: int = 5
) -> pd.DataFrame:
    """Results per named variation within one opening family (all games, analysed or not)."""
    where, params = f.sql("g")
    df = _df(
        con,
        f"""
        SELECT coalesce(g.opening_name, g.opening_family) AS line, g.my_color AS color,
               {_RESULTS},
               avg(a.my_accuracy) AS my_accuracy
        FROM game_facts g LEFT JOIN game_accuracy a USING (game_id)
        WHERE {where} AND g.opening_family = $family
        GROUP BY ALL HAVING count(*) >= $min_games
        ORDER BY games DESC
        """,
        {**params, "family": family, "min_games": min_games},
    )
    return _with_intervals(df)


def clock_curve(con: duckdb.DuckDBPyConnection, f: GameFilter, max_move: int = 60) -> pd.DataFrame:
    """Median clock left (share of base time) after each move number, me vs opponents."""
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        SELECT (mf.ply + 1) // 2 AS move_number, {_WHO} AS who,
               median(mf.clock_s / mf.base_s) AS clock_share, count(*) AS moves
        FROM move_facts mf JOIN game_facts g USING (game_id)
        WHERE {where} AND mf.base_s > 0 AND mf.clock_s IS NOT NULL
          AND (mf.ply + 1) // 2 <= $max_move
        GROUP BY ALL HAVING count(*) >= 30
        ORDER BY move_number, who
        """,
        {**params, "max_move": max_move},
    )


def time_trouble(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """Per time class: how often each side drops under 10% of base time, and the outcome."""
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        WITH per_game AS (
            SELECT g.game_id, g.time_class, g.my_score, g.my_outcome, g.end_reason,
                   min(mf.clock_s / mf.base_s) FILTER (WHERE mf.is_mine)     AS my_min,
                   min(mf.clock_s / mf.base_s) FILTER (WHERE NOT mf.is_mine) AS opp_min
            FROM move_facts mf JOIN game_facts g USING (game_id)
            WHERE {where} AND mf.base_s > 0 AND mf.clock_s IS NOT NULL
            GROUP BY ALL
        )
        SELECT time_class, count(*) AS games,
               avg((my_min < 0.1)::INT)  AS my_trouble_rate,
               avg((opp_min < 0.1)::INT) AS opp_trouble_rate,
               avg(my_score) FILTER (WHERE my_min < 0.1)  AS score_in_my_trouble,
               avg(my_score) FILTER (WHERE my_min >= 0.1) AS score_otherwise,
               count(*) FILTER (WHERE my_outcome = 'loss' AND end_reason = 'timeout')
                   AS lost_on_time,
               count(*) FILTER (WHERE my_outcome = 'win' AND end_reason = 'timeout')
                   AS won_on_time
        FROM per_game
        GROUP BY time_class ORDER BY games DESC
        """,
        params,
    )


def opponent_bands(con: duckdb.DuckDBPyConnection, f: GameFilter, width: int = 100) -> pd.DataFrame:
    """Results and accuracies by the opponent's absolute pre-game rating band."""
    where, params = f.sql("g")
    df = _df(
        con,
        f"""
        SELECT (floor(g.opp_pre_elo / $width) * $width)::INTEGER AS band, {_RESULTS},
               avg(g.opp_pre_elo - g.my_pre_elo) AS avg_rating_diff,
               avg(a.my_accuracy) AS my_accuracy, avg(a.opp_accuracy) AS opp_accuracy
        FROM game_facts g LEFT JOIN game_accuracy a USING (game_id)
        WHERE {where} AND g.opp_pre_elo IS NOT NULL
        GROUP BY band HAVING count(*) >= 10
        ORDER BY band
        """,
        {**params, "width": width},
    )
    return _with_intervals(df)


def frequent_opponents(
    con: duckdb.DuckDBPyConnection, f: GameFilter, min_games: int = 3
) -> pd.DataFrame:
    where, params = f.sql("g")
    df = _df(
        con,
        f"""
        SELECT g.opponent, {_RESULTS},
               arg_max(g.opp_pre_elo, g.end_time) AS last_rating,
               max(g.end_time)::DATE AS last_played
        FROM game_facts g
        WHERE {where}
        GROUP BY g.opponent HAVING count(*) >= $min_games
        ORDER BY games DESC, last_played DESC
        LIMIT 50
        """,
        {**params, "min_games": min_games},
    )
    return _with_intervals(df)


FAIR_PLAY_JUMP = 15.0  # accuracy points above the rating norm counted as "suspicious"


def _fair_play_games(con: duckdb.DuckDBPyConnection, f: GameFilter) -> str | None:
    """SQL for every game against an opponent whose account status is known, with their
    accuracy relative to what opponents of the same rating (100-point band) and time
    class normally play here; None before ``chesscoach opponent-status`` has run."""
    tables = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
    if "opponent_status" not in tables:
        return None
    where, _ = f.sql("g")
    return f"""
        WITH checked AS (
            SELECT g.game_id, g.end_time, g.time_class, g.opponent, g.opp_pre_elo,
                   g.my_outcome, g.my_score, g.expected_score, g.url,
                   CASE WHEN g.rated THEN g.rating_change END AS rating_change,
                   a.opp_accuracy, a.my_accuracy,
                   s.status = '{BANNED}' AS banned,
                   g.opp_pre_elo // 100 AS band
            FROM game_facts g
            JOIN opponent_status s ON s.username = lower(g.opponent)
            LEFT JOIN game_accuracy a USING (game_id)
            WHERE {where}
        ),
        norm AS (
            SELECT time_class, band, avg(opp_accuracy) AS normal_accuracy
            FROM checked WHERE NOT banned GROUP BY ALL
        )
        SELECT c.*, c.opp_accuracy - n.normal_accuracy AS above_normal
        FROM checked c LEFT JOIN norm n USING (time_class, band)
    """


def fair_play_summary(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """Results against opponents later closed for fair play vs everyone else (one row
    each, ``banned`` True/False). Empty when no statuses have been fetched."""
    sql = _fair_play_games(con, f)
    if sql is None:
        return pd.DataFrame()
    _, params = f.sql("g")
    return _df(
        con,
        f"""
        WITH games AS ({sql})
        SELECT banned,
               count(DISTINCT lower(opponent))              AS players,
               count(*)                                     AS games,
               count(*) FILTER (WHERE my_outcome = 'win')   AS wins,
               count(*) FILTER (WHERE my_outcome = 'draw')  AS draws,
               count(*) FILTER (WHERE my_outcome = 'loss')  AS losses,
               avg(my_score)                                AS score,
               avg(expected_score)                          AS expected,
               sum(my_score - expected_score)               AS score_vs_expected,
               coalesce(sum(rating_change), 0)              AS rating_change,
               avg(above_normal)                            AS above_normal,
               avg((above_normal > $jump)::INTEGER)         AS share_suspicious
        FROM games GROUP BY banned ORDER BY banned DESC
        """,
        {**params, "jump": FAIR_PLAY_JUMP},
    )


def fair_play_games(con: duckdb.DuckDBPyConnection, f: GameFilter) -> pd.DataFrame:
    """Every game against an opponent later closed for fair play, newest first."""
    sql = _fair_play_games(con, f)
    if sql is None:
        return pd.DataFrame()
    _, params = f.sql("g")
    return _df(
        con,
        f"""
        WITH games AS ({sql})
        SELECT end_time, time_class, opponent, opp_pre_elo, my_outcome, rating_change,
               opp_accuracy, my_accuracy, above_normal, url
        FROM games WHERE banned ORDER BY end_time DESC
        """,
        params,
    )


def recent_vs_previous(con: duckdb.DuckDBPyConnection, f: GameFilter, n: int) -> pd.DataFrame:
    """My last ``n`` analysed games against the ``n`` before them."""
    where, params = f.sql("g")
    return _df(
        con,
        f"""
        WITH per_game AS (
            SELECT g.game_id, g.end_time, g.my_score, g.expected_score, g.opp_pre_elo,
                   a.my_accuracy, a.opp_accuracy, a.my_acpl,
                   count(*) FILTER (WHERE mf.is_mine AND mf.classification = 'blunder')
                       AS blunders,
                   count(*) FILTER (WHERE mf.is_mine AND mf.classification IN {ERRORS})
                       AS errors,
                   coalesce(min(mf.clock_share) FILTER (WHERE mf.is_mine) < 0.1, false)
                       AS time_trouble
            FROM game_facts g
            JOIN game_accuracy a USING (game_id)
            JOIN move_facts mf USING (game_id)
            WHERE {where}
            GROUP BY ALL
        ), ranked AS (
            SELECT *, row_number() OVER (ORDER BY end_time DESC, game_id) AS rn
            FROM per_game
        )
        SELECT CASE WHEN rn <= $n THEN 'recent' ELSE 'previous' END AS period,
               count(*)                   AS games,
               min(end_time)::DATE        AS first_day,
               max(end_time)::DATE        AS last_day,
               avg(my_score)              AS score,
               avg(expected_score)        AS expected,
               avg(my_accuracy)           AS my_accuracy,
               avg(opp_accuracy)          AS opp_accuracy,
               avg(my_acpl)               AS my_acpl,
               avg(blunders)              AS blunders_per_game,
               avg(errors)                AS errors_per_game,
               avg(time_trouble::INT)     AS time_trouble_rate,
               avg(opp_pre_elo)           AS avg_opp_elo
        FROM ranked WHERE rn <= 2 * $n
        GROUP BY period ORDER BY period DESC
        """,
        {**params, "n": n},
    )
