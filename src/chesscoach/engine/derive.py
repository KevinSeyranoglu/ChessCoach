"""Turn cached engine evaluations into per-move analysis in the main database.

Pure SQL with the cache ATTACHed read-only: cheap (seconds), idempotent, and
re-run after every analysis batch and every ingest/rebuild. It mirrors
``scores.assess_move`` exactly (tests compare the two). Only games whose every
position has been evaluated are included, so a partial run never yields
half-analysed games.

Tables produced
---------------
move_analysis     one row per (game, ply): win% before/after (mover POV), losses,
                  accuracy, classification, best move and line, the opponent's
                  best reply, mate info.
critical_moments  up to MAX_MOMENTS rows per game: mistakes, blunders and missed
                  mates, ranked by win-probability lost.
game_accuracy,    built afterwards by ``chesscoach.patterns`` (see there).
move_tags
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from chesscoach.config import Config
from chesscoach.db import connect, run, scalar
from chesscoach.engine import scores
from chesscoach.engine.cache import SETTINGS_ID_RE, latest_settings, open_cache
from chesscoach.patterns.build import build_patterns

log = logging.getLogger(__name__)

MAX_MOMENTS = 5
ONLY_MOVE_MARGIN = 20.0  # win% gap between best and second-best move

_MACROS = f"""
CREATE OR REPLACE TEMP MACRO win_pct(cp, mate) AS
    CASE WHEN mate IS NOT NULL THEN CASE WHEN mate > 0 THEN 100.0 ELSE 0.0 END
         ELSE 50.0 + 50.0 * (2.0 / (1.0 + exp(-{scores.WIN_K}
              * greatest(-{scores.CP_CLAMP}, least({scores.CP_CLAMP}, cp)))) - 1.0)
    END;
CREATE OR REPLACE TEMP MACRO clamp_cp(cp, mate) AS
    CASE WHEN mate IS NOT NULL
         THEN CASE WHEN mate > 0 THEN {scores.CP_CLAMP} ELSE -{scores.CP_CLAMP} END
         ELSE greatest(-{scores.CP_CLAMP}, least({scores.CP_CLAMP}, cp))
    END;
"""

_MOVE_ANALYSIS = """
CREATE OR REPLACE TABLE move_analysis AS
WITH ev AS (
    SELECT * FROM cache.evals WHERE settings_id = '{sid}'
), joined AS (
    SELECT mv.game_id, mv.ply, mv.color, mv.is_mine, mv.san, mv.uci, mv.phase,
           mv.clock_s, mv.time_spent_s,
           b.move_uci AS best_move, b.pv_san AS best_line, a.move_uci AS reply_move,
           b.cp AS b_cp, b.mate AS b_mate,
           a.cp AS a_cp, a.mate AS a_mate,
           s.cp AS s_cp, s.mate AS s_mate
    FROM moves mv
    JOIN games g USING (game_id)
    JOIN ev b ON b.position_key = mv.position_before AND b.rank = 1
    JOIN ev a ON a.position_key = mv.position_after AND a.rank = 1
    LEFT JOIN ev s ON s.position_key = mv.position_before AND s.rank = 2
    WHERE g.is_standard
    QUALIFY count(*) OVER (PARTITION BY mv.game_id) = g.ply_count
)
SELECT
    game_id, ply, color, is_mine, san, uci, phase, clock_s, time_spent_s,
    best_move, best_line,
    reply_move,                                                         -- opponent's best reply
    uci = best_move OR coalesce(a_mate = 0, false)    AS played_best,   -- mate is always best
    win_pct(b_cp, b_mate)                             AS win_before,    -- mover POV
    100.0 - win_pct(a_cp, a_mate)                     AS win_after,     -- mover POV
    greatest(0.0, win_before - win_after)             AS win_loss,
    clamp_cp(b_cp, b_mate)                            AS cp_before,
    -clamp_cp(a_cp, a_mate)                           AS cp_after,
    greatest(0, cp_before - cp_after)                 AS cp_loss,
    b_mate                                            AS mate_before,   -- >0: mover mates
    -a_mate                                           AS mate_after,    -- >=0: mover mates/mated
    CASE WHEN s_cp IS NULL AND s_mate IS NULL THEN NULL
         ELSE win_before - win_pct(s_cp, s_mate) END  AS best_margin,   -- best vs 2nd best
    greatest(0.0, least(100.0,
        {acc_a} * exp(-{acc_b} * win_loss) - {acc_c} + {acc_bonus})) AS accuracy,
    CASE WHEN played_best THEN 'best'
         WHEN win_loss <= {excellent} THEN 'excellent'
         WHEN win_loss <= {good} THEN 'good'
         WHEN win_loss <= {inaccuracy} THEN 'inaccuracy'
         WHEN win_loss <= {mistake} THEN 'mistake'
         ELSE 'blunder' END                           AS classification,
    coalesce(b_mate > 0 AND NOT coalesce(-a_mate >= 0, false), false) AS missed_mate,
    '{sid}'                                           AS settings_id
FROM joined
ORDER BY game_id, ply
"""

_CRITICAL = """
CREATE OR REPLACE TABLE critical_moments AS
SELECT
    ma.game_id, ma.ply, ma.color, ma.is_mine, ma.san, ma.best_move, ma.best_line,
    ma.win_before, ma.win_after, ma.win_loss, ma.classification,
    CASE WHEN ma.missed_mate THEN 'missed_mate' ELSE ma.classification END AS kind,
    ma.win_before >= 50 AND ma.win_after < 50                        AS lost_the_lead,
    coalesce(ma.best_margin >= {only_move}, false)                   AS only_move,
    d.pv_san AS deep_best_line, d.cp AS deep_cp, d.mate AS deep_mate,
    row_number() OVER (
        PARTITION BY ma.game_id ORDER BY ma.missed_mate DESC, ma.win_loss DESC, ma.ply
    ) AS moment_rank
FROM move_analysis ma
JOIN moves mv USING (game_id, ply)
LEFT JOIN cache.evals d
       ON d.position_key = mv.position_before AND d.settings_id = '{deep_sid}' AND d.rank = 1
WHERE ma.classification IN ('mistake', 'blunder') OR ma.missed_mate
QUALIFY moment_rank <= {max_moments}
ORDER BY ma.game_id, moment_rank
"""


@dataclass(frozen=True)
class DeriveReport:
    settings_id: str
    games: int
    moves: int
    critical_moments: int
    tagged_moves: int


def derive_analysis(cfg: Config) -> DeriveReport | None:
    """(Re)build move_analysis and critical_moments. None if nothing is analysed yet."""
    cache_path = cfg.paths.engine_cache_path
    if not cache_path.exists() or not cfg.paths.db_path.exists():
        return None
    with open_cache(cache_path) as cache:
        sid = latest_settings(cache, cfg.engine.nodes, cfg.engine.multipv)
        deep_sid = latest_settings(cache, cfg.engine.deep_nodes, cfg.engine.multipv)
    if sid is None:
        return None
    for value in (sid, deep_sid):
        # Settings ids are interpolated into SQL; they are our own slugs, checked here.
        if value is not None and not SETTINGS_ID_RE.match(value):
            raise ValueError(f"unexpected settings id {value!r}")

    t = cfg.classification
    with connect(cfg.paths.db_path) as con:
        quoted = str(cache_path).replace("'", "''")
        run(con, f"ATTACH '{quoted}' AS cache (READ_ONLY)")
        try:
            run(con, _MACROS)
            run(
                con,
                _MOVE_ANALYSIS.format(
                    sid=sid,
                    acc_a=scores.ACC_A,
                    acc_b=scores.ACC_B,
                    acc_c=scores.ACC_C,
                    acc_bonus=scores.ACC_BONUS,
                    excellent=float(t.excellent),
                    good=float(t.good),
                    inaccuracy=float(t.inaccuracy),
                    mistake=float(t.mistake),
                ),
            )
            run(
                con,
                _CRITICAL.format(
                    only_move=ONLY_MOVE_MARGIN,
                    deep_sid=deep_sid or "",
                    max_moments=MAX_MOMENTS,
                ),
            )
            run(con, "INSERT OR REPLACE INTO meta VALUES ('analysis_settings', ?)", [sid])
            tagged = build_patterns(con, cfg)
            report = DeriveReport(
                settings_id=sid,
                games=int(scalar(con, "SELECT count(DISTINCT game_id) FROM move_analysis")),
                moves=int(scalar(con, "SELECT count(*) FROM move_analysis")),
                critical_moments=int(scalar(con, "SELECT count(*) FROM critical_moments")),
                tagged_moves=tagged,
            )
        finally:
            run(con, "DETACH cache")
    log.info("Analysis derived for %d games (%s)", report.games, sid)
    return report
