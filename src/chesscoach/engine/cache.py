"""The engine evaluation cache (``data/engine_cache.duckdb``).

Kept in its own file because it is the one expensive artefact: `chesscoach rebuild`
recreates the main database from raw archives in seconds, but never touches this.
Evaluations are keyed by position (Zobrist) and engine settings, so a position
reached in many games is analysed once, and changing the engine or the budget
starts a separate set instead of mixing results.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from chesscoach.db import connect, run

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    settings_id VARCHAR PRIMARY KEY,
    engine      VARCHAR NOT NULL,          -- UCI id name, e.g. 'Stockfish 17.1'
    nodes       BIGINT  NOT NULL,          -- search budget per position
    multipv     INTEGER NOT NULL,
    created_at  TIMESTAMP NOT NULL
);
CREATE TABLE IF NOT EXISTS evals (
    position_key UBIGINT  NOT NULL,
    settings_id  VARCHAR  NOT NULL,
    rank         TINYINT  NOT NULL,        -- 1 = engine's best line
    move_uci     VARCHAR,                  -- first move of the line; NULL if no legal move
    cp           INTEGER,                  -- side-to-move POV; NULL when mate is set
    mate         INTEGER,                  -- side-to-move POV; 0 = side to move is mated
    depth        SMALLINT,
    seldepth     SMALLINT,
    nodes        BIGINT,
    pv_uci       VARCHAR,                  -- up to 12 plies, space separated
    pv_san       VARCHAR,
    PRIMARY KEY (position_key, settings_id, rank)
);
"""

EVAL_COLUMNS = (
    "position_key",
    "settings_id",
    "rank",
    "move_uci",
    "cp",
    "mate",
    "depth",
    "seldepth",
    "nodes",
    "pv_uci",
    "pv_san",
)
_SLUG = re.compile(r"[^a-z0-9.]+")
SETTINGS_ID_RE = re.compile(r"^[a-z0-9.\-]+:n\d+:pv\d+$")


def settings_id(engine: str, nodes: int, multipv: int) -> str:
    slug = _SLUG.sub("-", engine.lower()).strip("-") or "engine"
    return f"{slug}:n{nodes}:pv{multipv}"


def open_cache(path: Path) -> duckdb.DuckDBPyConnection:
    con = connect(path)
    run(con, SCHEMA)
    return con


def register_settings(
    con: duckdb.DuckDBPyConnection, sid: str, engine: str, nodes: int, multipv: int
) -> None:
    run(
        con,
        "INSERT OR IGNORE INTO settings VALUES (?, ?, ?, ?, ?)",
        [sid, engine, nodes, multipv, datetime.now(UTC).replace(tzinfo=None)],
    )


def cached_keys(con: duckdb.DuckDBPyConnection, sid: str) -> set[int]:
    rows = run(con, "SELECT DISTINCT position_key FROM evals WHERE settings_id = ?", [sid])
    return {int(r[0]) for r in rows}


def latest_settings(con: duckdb.DuckDBPyConnection, nodes: int, multipv: int) -> str | None:
    """Most recently created settings id for this budget (any engine version)."""
    rows = run(
        con,
        """
        SELECT settings_id FROM settings WHERE nodes = ? AND multipv = ?
        ORDER BY created_at DESC LIMIT 1
        """,
        [nodes, multipv],
    )
    return str(rows[0][0]) if rows else None
