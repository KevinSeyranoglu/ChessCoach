"""Database integrity checks (`chesscoach check`) and table fingerprints.

Each SQL check counts violating rows; zero means the check passes. The raw-coverage
check compares the database against the raw archives themselves, so it catches
games that were silently dropped anywhere in the pipeline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import duckdb

from chesscoach.config import Config
from chesscoach.db import run, scalar
from chesscoach.db.ingest import file_sha256, raw_months

FINGERPRINT_TABLES = ("games", "moves", "positions")

# (name, what a violation means, SQL counting violations). `$user` = configured username.
_SQL_CHECKS: tuple[tuple[str, str, str], ...] = (
    (
        "ply_count_matches_moves",
        "games whose ply_count differs from their move rows, or with gaps in ply numbers",
        """
        SELECT count(*) FROM games g
        LEFT JOIN (
            SELECT game_id, count(*) AS n, min(ply) AS lo, max(ply) AS hi
            FROM moves GROUP BY game_id
        ) m USING (game_id)
        WHERE coalesce(m.n, 0) <> g.ply_count OR (m.n > 0 AND (m.lo <> 1 OR m.hi <> m.n))
        """,
    ),
    (
        "no_orphan_moves",
        "move rows without a game",
        "SELECT count(*) FROM moves ANTI JOIN games USING (game_id)",
    ),
    (
        "positions_exist",
        "move rows referencing a position that is not in positions",
        """
        SELECT count(*) FROM moves m
        WHERE NOT EXISTS (SELECT 1 FROM positions p WHERE p.position_key = m.position_before)
           OR NOT EXISTS (SELECT 1 FROM positions p WHERE p.position_key = m.position_after)
        """,
    ),
    (
        "result_consistent",
        "games whose PGN result disagrees with the per-player result codes",
        """
        SELECT count(*) FROM games
        WHERE my_outcome <> 'aborted' AND NOT (
               (result = '1-0' AND white_result = 'win')
            OR (result = '0-1' AND black_result = 'win')
            OR (result = '1/2-1/2' AND my_outcome = 'draw'))
        """,
    ),
    (
        "score_matches_outcome",
        "games whose my_score disagrees with my_outcome",
        """
        SELECT count(*) FROM games
        WHERE my_score IS DISTINCT FROM
              CASE my_outcome WHEN 'win' THEN 1.0 WHEN 'draw' THEN 0.5 WHEN 'loss' THEN 0.0 END
        """,
    ),
    (
        "my_color_matches_player",
        "games where my_color does not point at the configured username",
        """
        SELECT count(*) FROM games
        WHERE lower(CASE my_color WHEN 'white' THEN white ELSE black END) <> $user
        """,
    ),
    (
        "is_mine_consistent",
        "moves whose is_mine flag disagrees with the game's my_color",
        """
        SELECT count(*) FROM moves m JOIN games g USING (game_id)
        WHERE m.is_mine <> (m.color = g.my_color)
        """,
    ),
    (
        "sides_alternate",
        "moves (standard start) whose colour does not match ply parity",
        """
        SELECT count(*) FROM moves m JOIN games g USING (game_id)
        WHERE g.initial_fen IS NULL
          AND m.color <> CASE WHEN m.ply % 2 = 1 THEN 'white' ELSE 'black' END
        """,
    ),
    (
        "clocks_valid",
        "moves with a negative clock or time spent",
        "SELECT count(*) FROM moves WHERE clock_s < 0 OR time_spent_s < 0",
    ),
    (
        "time_order",
        "games that end before they start",
        "SELECT count(*) FROM games WHERE end_time < start_time",
    ),
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def run_checks(con: duckdb.DuckDBPyConnection, cfg: Config) -> list[CheckResult]:
    username = cfg.chesscom.require_username()
    results = [_raw_coverage(con, cfg, username), _ingest_up_to_date(con, cfg, username)]
    for name, meaning, sql in _SQL_CHECKS:
        params = {"user": username} if "$user" in sql else None
        violations = int(scalar(con, sql, params) or 0)
        detail = "ok" if violations == 0 else f"{violations} {meaning}"
        results.append(CheckResult(name, violations == 0, detail))
    return results


def fingerprint(con: duckdb.DuckDBPyConnection) -> dict[str, tuple[int, int]]:
    """Row count and order-independent content hash per table."""
    result: dict[str, tuple[int, int]] = {}
    for table in FINGERPRINT_TABLES:
        rows, digest = run(
            con, f"SELECT count(*), coalesce(bit_xor(hash(x)), 0) FROM {table} AS x"
        )[0]
        result[table] = (int(rows), int(digest))
    return result


def _raw_coverage(con: duckdb.DuckDBPyConnection, cfg: Config, username: str) -> CheckResult:
    raw_ids: set[str] = set()
    for path in raw_months(cfg.paths.raw_dir / username).values():
        data = json.loads(path.read_bytes())
        raw_ids.update(str(g.get("uuid")) for g in data.get("games", []) if isinstance(g, dict))
    db_ids = {row[0] for row in run(con, "SELECT game_id FROM games")}
    error_ids = {row[0] for row in run(con, "SELECT game_id FROM ingest_errors")}

    missing = raw_ids - db_ids - error_ids
    unknown = db_ids - raw_ids
    detail = f"{len(raw_ids)} raw games: {len(db_ids)} loaded, {len(error_ids)} unparseable"
    if missing:
        detail += f", {len(missing)} MISSING"
    if unknown:
        detail += f", {len(unknown)} in DB but not in raw"
    return CheckResult("raw_coverage", not missing and not unknown, detail)


def _ingest_up_to_date(con: duckdb.DuckDBPyConnection, cfg: Config, username: str) -> CheckResult:
    loaded = dict(run(con, "SELECT source_month, sha256 FROM ingest_log"))
    months = raw_months(cfg.paths.raw_dir / username)
    stale = sorted(k for k, path in months.items() if loaded.get(k) != file_sha256(path))
    if stale:
        return CheckResult(
            "ingest_up_to_date",
            False,
            f"{len(stale)} raw month(s) changed since ingest ({', '.join(stale)}); "
            "run `chesscoach ingest`",
        )
    return CheckResult("ingest_up_to_date", True, f"{len(months)} month(s) current")
