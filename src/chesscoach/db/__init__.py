"""DuckDB analytical database: schema, ETL from raw archives, integrity checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb


def connect(path: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only)


def run(con: duckdb.DuckDBPyConnection, sql: str, params: Any = None) -> list[tuple[Any, ...]]:
    """Execute and fully consume the result.

    DuckDB 2.x refuses further work on a connection (e.g. ``unregister``) while a
    previous statement's result is unfinished — including DML row counts and
    partially fetched queries — so every statement goes through here.
    """
    return con.execute(sql, params).fetchall()


def scalar(con: duckdb.DuckDBPyConnection, sql: str, params: Any = None) -> Any:
    rows = run(con, sql, params)
    return rows[0][0] if rows else None
