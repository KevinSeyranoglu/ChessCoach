"""Which opponents Chess.com later closed for fair-play violations.

Each opponent's account status comes from the public profile endpoint and is kept in
``opponent_status`` in the analytics database. That table is fetched data, not derived
from ``data/raw``, so ``rebuild`` leaves it alone (it is not in the ingest drop list).

Closed accounts stay closed, so they are never asked about again. Open accounts are
re-checked after ``recheck_after`` because bans usually come weeks after the games;
by default only opponents from recent games are re-checked, which keeps the daily
update to a few hundred requests at most.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import duckdb

from chesscoach.collect.client import ChessComClient, ChessComError
from chesscoach.config import Config
from chesscoach.db import connect, run

log = logging.getLogger(__name__)

BANNED = "closed:fair_play_violations"
NOT_FOUND = "not_found"  # the account no longer exists at all
RECENT_DAYS = 30
RECHECK_AFTER = timedelta(days=7)
_BATCH = 100  # rows per write; the database is only locked for a moment each time

TABLE_SQL = """
CREATE TABLE IF NOT EXISTS opponent_status (
    username   VARCHAR PRIMARY KEY,   -- lower case
    status     VARCHAR NOT NULL,
    checked_at TIMESTAMP NOT NULL     -- UTC
)
"""


@dataclass
class StatusReport:
    checked: int = 0
    newly_banned: list[str] = field(default_factory=list)
    failed: int = 0
    remaining: int = 0  # left out by ``limit``


def ensure_table(con: duckdb.DuckDBPyConnection) -> None:
    run(con, TABLE_SQL)


def pending_opponents(
    con: duckdb.DuckDBPyConnection,
    *,
    since: date | None,
    recheck_after: timedelta,
    now: datetime,
) -> list[str]:
    """Never-checked opponents first, then open accounts due for a re-check (only
    those played on or after ``since``, or all when it is None), most recent first."""
    rows = run(
        con,
        f"""
        WITH o AS (
            SELECT lower(opponent) AS username, max(end_time) AS last_played
            FROM game_facts
            WHERE is_standard AND my_outcome <> 'aborted'
            GROUP BY 1
        )
        SELECT o.username
        FROM o LEFT JOIN opponent_status s ON s.username = o.username
        WHERE s.status IS NULL
           OR (s.status NOT LIKE 'closed%' AND s.status <> '{NOT_FOUND}'
               AND s.checked_at < $due
               AND ($since::DATE IS NULL OR o.last_played >= $since::DATE))
        ORDER BY s.status IS NOT NULL, o.last_played DESC
        """,
        {"due": (now - recheck_after).replace(tzinfo=None), "since": since},
    )
    return [str(r[0]) for r in rows]


def refresh_statuses(
    cfg: Config,
    client: ChessComClient,
    *,
    since: date | None = None,
    recheck_after: timedelta = RECHECK_AFTER,
    limit: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> StatusReport:
    with connect(cfg.paths.db_path) as con:
        ensure_table(con)
        todo = pending_opponents(con, since=since, recheck_after=recheck_after, now=now())
        before = dict(run(con, "SELECT username, status FROM opponent_status"))
    report = StatusReport()
    if limit is not None:
        report.remaining = max(0, len(todo) - limit)
        todo = todo[:limit]

    batch: list[tuple[str, str, datetime]] = []
    try:
        for i, username in enumerate(todo, 1):
            try:
                status = client.player_status(username) or NOT_FOUND
            except ChessComError as exc:
                log.warning("status of %s: %s", username, exc)
                report.failed += 1
                continue
            report.checked += 1
            if status == BANNED and before.get(username) != BANNED:
                report.newly_banned.append(username)
            batch.append((username, status, now().replace(tzinfo=None)))
            if len(batch) >= _BATCH:
                _save(cfg, batch)
            if progress:
                progress(i, len(todo))
    finally:  # keep what was fetched, also on Ctrl+C
        _save(cfg, batch)
    return report


def _save(cfg: Config, batch: list[tuple[str, str, datetime]]) -> None:
    if not batch:
        return
    with connect(cfg.paths.db_path) as con:
        con.executemany("INSERT OR REPLACE INTO opponent_status VALUES (?, ?, ?)", batch)
    batch.clear()
