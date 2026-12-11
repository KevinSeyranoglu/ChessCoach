"""ETL: raw monthly archives -> DuckDB, incremental by each month file's SHA-256.

A month is (re)loaded when its raw file's hash differs from the one recorded in
``ingest_log``; loading a month replaces all of its games, so re-running is
idempotent. ``rebuild`` drops everything and reloads from raw, which yields
identical tables (see ``checks.fingerprint``). Parsing runs in worker processes,
one month per task; all database writes happen in a single transaction.

Duplicates: a game repeated inside a month keeps its last copy; a game already
loaded from another month is replaced by the copy being loaded (months load in
chronological order, so the newest archive wins).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa

from chesscoach.config import Config
from chesscoach.db import connect, run, scalar
from chesscoach.pgn.parse import GameRow, MoveRow, ParsedGame, ParseError, parse_game

log = logging.getLogger(__name__)

# Bump when schema.sql changes incompatibly; an older database then needs `rebuild`.
SCHEMA_VERSION = "2"
_DROP_ORDER = (
    "VIEW IF EXISTS move_facts",  # derived by chesscoach.patterns
    "TABLE IF EXISTS move_tags",
    "TABLE IF EXISTS game_accuracy",
    "TABLE IF EXISTS critical_moments",  # derived by engine.derive
    "TABLE IF EXISTS move_analysis",
    "VIEW IF EXISTS game_facts",
    "VIEW IF EXISTS openings",
    "VIEW IF EXISTS players",
    "TABLE IF EXISTS moves",
    "TABLE IF EXISTS positions",
    "TABLE IF EXISTS games",
    "TABLE IF EXISTS ingest_errors",
    "TABLE IF EXISTS ingest_log",
    "TABLE IF EXISTS meta",
)
# Zobrist keys use the full unsigned 64-bit range, beyond what Arrow infers from ints.
_ARROW_TYPES = {
    "position_before": pa.uint64(),
    "position_after": pa.uint64(),
    "position_key": pa.uint64(),
}


class IngestError(RuntimeError):
    """Ingest cannot proceed (no raw data, outdated schema, ...)."""


@dataclass
class MonthBatch:
    key: str
    sha256: str
    raw_games: int
    games: pa.Table
    moves: pa.Table
    positions: pa.Table
    errors: list[tuple[str, str | None, str]]
    duplicates: int


@dataclass
class IngestReport:
    months_loaded: list[str] = field(default_factory=list)
    months_unchanged: int = 0
    games: int = 0
    moves: int = 0
    new_positions: int = 0
    errors: int = 0
    duplicates: int = 0


def raw_months(user_dir: Path) -> dict[str, Path]:
    """Raw archive files keyed by 'YYYY-MM', in chronological order."""
    paths = sorted(user_dir.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9].json"))
    return {f"{p.parent.name}-{p.stem}": p for p in paths}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest(cfg: Config, *, rebuild: bool = False, workers: int | None = None) -> IngestReport:
    username = cfg.chesscom.require_username()
    months = raw_months(cfg.paths.raw_dir / username)
    if not months:
        raise IngestError(f"No raw archives for {username}; run `chesscoach sync` first.")

    loaded = {} if rebuild else _loaded_hashes(cfg.paths.db_path)
    todo = [key for key, path in months.items() if loaded.get(key) != file_sha256(path)]
    report = IngestReport(months_unchanged=len(months) - len(todo))
    if not todo and not rebuild:
        return report

    batches = _parse_months([(key, months[key], username) for key in todo], workers)
    with connect(cfg.paths.db_path) as con:
        con.begin()
        try:
            if rebuild:
                for obj in _DROP_ORDER:
                    run(con, f"DROP {obj}")
            _ensure_schema(con)
            for batch in batches:
                _load_month(con, batch, report)
            con.commit()
        except Exception:
            con.rollback()
            raise
    return report


def _loaded_hashes(db_path: Path) -> dict[str, str]:
    if not db_path.exists():
        return {}
    with connect(db_path, read_only=True) as con:
        tables = {row[0] for row in run(con, "SELECT table_name FROM duckdb_tables()")}
        if "meta" not in tables:
            return {}
        version = scalar(con, "SELECT value FROM meta WHERE key = 'schema_version'")
        if version != SCHEMA_VERSION:
            raise IngestError("Database schema is outdated; run `chesscoach rebuild`.")
        return dict(run(con, "SELECT source_month, sha256 FROM ingest_log"))


def _ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
    run(con, resources.files("chesscoach.db").joinpath("schema.sql").read_text("utf-8"))
    run(
        con,
        "INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)",
        [SCHEMA_VERSION],
    )


def _parse_months(tasks: Sequence[tuple[str, Path, str]], workers: int | None) -> list[MonthBatch]:
    n_workers = min(workers or os.cpu_count() or 1, len(tasks))
    if n_workers <= 1:
        return [_parse_month(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(_parse_month, tasks))


def _parse_month(task: tuple[str, Path, str]) -> MonthBatch:
    key, path, username = task
    content = path.read_bytes()  # hash exactly the bytes that get parsed
    data = json.loads(content)
    raw_games = data.get("games", []) if isinstance(data, dict) else []

    by_id: dict[str, ParsedGame] = {}
    errors: list[tuple[str, str | None, str]] = []
    duplicates = 0
    for raw in raw_games:
        try:
            parsed = parse_game(raw, username, key)
        except ParseError as exc:
            game_id = raw.get("uuid") if isinstance(raw, dict) else None
            errors.append((key, str(game_id) if game_id else None, str(exc)))
            continue
        if parsed.game.game_id in by_id:
            duplicates += 1
        by_id[parsed.game.game_id] = parsed

    ordered = sorted(by_id.values(), key=lambda p: (p.game.end_time, p.game.game_id))
    positions: dict[int, str] = {}
    for parsed in ordered:
        positions.update(parsed.positions)
    keys = sorted(positions)

    if errors:
        log.warning("%s: %d game(s) could not be parsed", key, len(errors))
    return MonthBatch(
        key=key,
        sha256=hashlib.sha256(content).hexdigest(),
        raw_games=len(raw_games),
        games=_to_table([p.game for p in ordered], GameRow),
        moves=_to_table([m for p in ordered for m in p.moves], MoveRow),
        positions=pa.table(
            {
                "position_key": pa.array(keys, pa.uint64()),
                "epd": pa.array([positions[k] for k in keys], pa.string()),
            }
        ),
        errors=errors,
        duplicates=duplicates,
    )


def _to_table(rows: Sequence[Any], row_type: type[Any]) -> pa.Table:
    return pa.table(
        {
            f.name: pa.array([getattr(r, f.name) for r in rows], type=_ARROW_TYPES.get(f.name))
            for f in fields(row_type)
        }
    )


def _load_month(con: duckdb.DuckDBPyConnection, batch: MonthBatch, report: IngestReport) -> None:
    key = batch.key
    run(
        con,
        "DELETE FROM moves WHERE game_id IN (SELECT game_id FROM games WHERE source_month = ?)",
        [key],
    )
    run(con, "DELETE FROM games WHERE source_month = ?", [key])
    run(con, "DELETE FROM ingest_errors WHERE source_month = ?", [key])

    con.register("batch_games", batch.games)
    con.register("batch_moves", batch.moves)
    con.register("batch_positions", batch.positions)
    try:
        cross = _scalar(
            con, "SELECT count(*) FROM games WHERE game_id IN (SELECT game_id FROM batch_games)"
        )
        if cross:
            log.warning("%s: replacing %d game(s) already loaded from another month", key, cross)
            run(con, "DELETE FROM moves WHERE game_id IN (SELECT game_id FROM batch_games)")
            run(con, "DELETE FROM games WHERE game_id IN (SELECT game_id FROM batch_games)")

        positions_before = _scalar(con, "SELECT count(*) FROM positions")
        run(con, "INSERT INTO games BY NAME SELECT * FROM batch_games")
        run(con, "INSERT INTO moves BY NAME SELECT * FROM batch_moves")
        run(con, "INSERT OR IGNORE INTO positions BY NAME SELECT * FROM batch_positions")
        new_positions = _scalar(con, "SELECT count(*) FROM positions") - positions_before
    finally:
        for name in ("batch_games", "batch_moves", "batch_positions"):
            con.unregister(name)

    if batch.errors:
        con.executemany("INSERT INTO ingest_errors VALUES (?, ?, ?)", batch.errors)
    run(
        con,
        "INSERT OR REPLACE INTO ingest_log VALUES (?, ?, ?, ?, ?, ?)",
        [
            key,
            batch.sha256,
            batch.raw_games,
            batch.games.num_rows,
            len(batch.errors),
            datetime.now(UTC).replace(tzinfo=None),
        ],
    )

    report.months_loaded.append(key)
    report.games += batch.games.num_rows
    report.moves += batch.moves.num_rows
    report.new_positions += new_positions
    report.errors += len(batch.errors)
    report.duplicates += batch.duplicates + cross
    log.info("%s: %d games, %d moves loaded", key, batch.games.num_rows, batch.moves.num_rows)


def _scalar(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    return int(scalar(con, sql) or 0)
