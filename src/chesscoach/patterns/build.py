"""Build the pattern tables after every engine derivation.

game_accuracy  one row per analysed game: Lichess game accuracy and average
               centipawn loss for both sides. Recomputed in full (seconds).
move_tags      (game_id, ply, tag, tag_rank) for every inaccuracy or worse, by
               either side; tag_rank 1 is the primary tag. Incremental: only
               moves without tags are tagged, so a new game costs milliseconds.
move_facts     view joining move_analysis, moves, game clocks and tags — what
               the profile queries read.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import duckdb
import pyarrow as pa

from chesscoach.config import Config
from chesscoach.db import run, scalar
from chesscoach.engine import scores
from chesscoach.patterns.tags import TagInput, tag_rows

log = logging.getLogger(__name__)

CHUNK = 2000  # moves per worker task
PARALLEL_FROM = 5000  # below this, tag in-process

_TAGS_TABLE = """
CREATE TABLE IF NOT EXISTS move_tags (
    game_id     VARCHAR NOT NULL,
    ply         SMALLINT NOT NULL,
    tag         VARCHAR NOT NULL,
    tag_rank    TINYINT NOT NULL,       -- 1 = primary tag
    settings_id VARCHAR NOT NULL,       -- engine settings the best/reply moves came from
    PRIMARY KEY (game_id, ply, tag)
)
"""

_CANDIDATES = """
SELECT ma.game_id, ma.ply, ma.settings_id FROM move_analysis ma
WHERE ma.classification IN ('inaccuracy', 'mistake', 'blunder') OR ma.missed_mate
"""

_MOVE_FACTS = """
CREATE OR REPLACE VIEW move_facts AS
SELECT
    ma.*,
    mv.piece, mv.is_capture, mv.is_check, mv.material_balance,
    g.base_s, g.inc_s,
    coalesce(
        lag(mv.clock_s) OVER (PARTITION BY mv.game_id, mv.color ORDER BY mv.ply),
        g.base_s
    )                                                AS clock_before_s,
    clock_before_s / nullif(g.base_s, 0)             AS clock_share,   -- of base time
    t.tags,
    t.primary_tag
FROM move_analysis ma
JOIN moves mv USING (game_id, ply)
JOIN games g USING (game_id)
LEFT JOIN (
    SELECT game_id, ply,
           list(tag ORDER BY tag_rank) AS tags,
           arg_min(tag, tag_rank)      AS primary_tag
    FROM move_tags GROUP BY game_id, ply
) t USING (game_id, ply)
"""


def build_patterns(con: duckdb.DuckDBPyConnection, cfg: Config) -> int:
    """Refresh game_accuracy, move_tags and move_facts. Returns tagged move count."""
    _build_game_accuracy(con)
    _update_tags(con, cfg.engine.effective_workers)
    run(con, _MOVE_FACTS)
    return int(scalar(con, "SELECT count(DISTINCT (game_id, ply)) FROM move_tags"))


def _build_game_accuracy(con: duckdb.DuckDBPyConnection) -> None:
    rows = run(
        con,
        """
        SELECT game_id,
               list(CASE WHEN color = 'white' THEN cp_after ELSE -cp_after END ORDER BY ply),
               arg_min(cp_before, ply),  -- start position, White to move (standard games)
               avg(cp_loss) FILTER (WHERE color = 'white'),
               avg(cp_loss) FILTER (WHERE color = 'black')
        FROM move_analysis GROUP BY game_id
        """,
    )
    ids, white, black, white_acpl, black_acpl = [], [], [], [], []
    for game_id, cps, initial, w_acpl, b_acpl in rows:
        w, b = scores.game_accuracy(cps, initial)
        ids.append(game_id)
        white.append(w)
        black.append(b)
        white_acpl.append(w_acpl)
        black_acpl.append(b_acpl)
    table = pa.table(
        {
            "game_id": pa.array(ids, pa.string()),
            "white_accuracy": pa.array(white, pa.float64()),
            "black_accuracy": pa.array(black, pa.float64()),
            "white_acpl": pa.array(white_acpl, pa.float64()),
            "black_acpl": pa.array(black_acpl, pa.float64()),
        }
    )
    con.register("acc_batch", table)
    try:
        run(
            con,
            """
            CREATE OR REPLACE TABLE game_accuracy AS
            SELECT a.game_id, a.white_accuracy, a.black_accuracy,
                   CASE WHEN g.my_color = 'white' THEN a.white_accuracy
                        ELSE a.black_accuracy END AS my_accuracy,
                   CASE WHEN g.my_color = 'white' THEN a.black_accuracy
                        ELSE a.white_accuracy END AS opp_accuracy,
                   CASE WHEN g.my_color = 'white' THEN a.white_acpl
                        ELSE a.black_acpl END     AS my_acpl,
                   CASE WHEN g.my_color = 'white' THEN a.black_acpl
                        ELSE a.white_acpl END     AS opp_acpl
            FROM acc_batch a JOIN games g USING (game_id)
            ORDER BY g.end_time
            """,
        )
    finally:
        con.unregister("acc_batch")


def _update_tags(con: duckdb.DuckDBPyConnection, workers: int) -> None:
    run(con, _TAGS_TABLE)
    # Drop tags for moves that are no longer candidates or came from other settings.
    run(
        con,
        f"""
        DELETE FROM move_tags t WHERE NOT EXISTS (
            SELECT 1 FROM ({_CANDIDATES}) c
            WHERE c.game_id = t.game_id AND c.ply = t.ply AND c.settings_id = t.settings_id
        )
        """,
    )
    todo: list[TagInput] = [
        (str(r[0]), int(r[1]), *r[2:])
        for r in run(
            con,
            f"""
            SELECT ma.game_id, ma.ply, p.epd, ma.uci, ma.best_move, ma.reply_move,
                   ma.mate_before, ma.mate_after, ma.missed_mate, ma.best_margin
            FROM ({_CANDIDATES}) c
            JOIN move_analysis ma USING (game_id, ply)
            JOIN moves mv USING (game_id, ply)
            JOIN positions p ON p.position_key = mv.position_before
            WHERE NOT EXISTS (
                SELECT 1 FROM move_tags t WHERE t.game_id = c.game_id AND t.ply = c.ply
            )
            ORDER BY ma.game_id, ma.ply
            """,
        )
    ]
    if not todo:
        return
    sid = str(scalar(con, "SELECT any_value(settings_id) FROM move_analysis"))
    log.info("Tagging %d moves", len(todo))
    if len(todo) < PARALLEL_FROM or workers <= 1:
        tagged = tag_rows(todo)
    else:
        chunks = [todo[i : i + CHUNK] for i in range(0, len(todo), CHUNK)]
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            tagged = [row for part in pool.map(tag_rows, chunks) for row in part]

    table = pa.table(
        {
            "game_id": pa.array([r[0] for r in tagged], pa.string()),
            "ply": pa.array([r[1] for r in tagged], pa.int16()),
            "tag": pa.array([r[2] for r in tagged], pa.string()),
            "tag_rank": pa.array([r[3] for r in tagged], pa.int8()),
        }
    )
    con.register("tag_batch", table)
    try:
        run(
            con,
            "INSERT INTO move_tags SELECT game_id, ply, tag, tag_rank, $sid FROM tag_batch",
            {"sid": sid},
        )
    finally:
        con.unregister("tag_batch")
