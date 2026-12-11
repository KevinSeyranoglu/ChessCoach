"""Coaching memory (``data/coach.duckdb``): past sessions and training recommendations.

Kept apart from the main database, which `chesscoach rebuild` recreates from raw
archives at will; coaching history cannot be rebuilt, so it lives on its own.
The coach reads it back through tools, which is what lets it follow up on its own
earlier advice ("last month I suggested X; since then ...").
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chesscoach.db import connect, run

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id    VARCHAR PRIMARY KEY,
    started_at    TIMESTAMP NOT NULL,
    kind          VARCHAR NOT NULL,         -- ask | review | weaknesses | plan | chat
    question      VARCHAR NOT NULL,
    answer        VARCHAR NOT NULL,
    model         VARCHAR NOT NULL,
    tool_calls    INTEGER NOT NULL,
    input_tokens  BIGINT NOT NULL,
    output_tokens BIGINT NOT NULL
);
CREATE TABLE IF NOT EXISTS recommendations (
    rec_id      VARCHAR PRIMARY KEY,
    created_at  TIMESTAMP NOT NULL,
    session_id  VARCHAR,
    focus_area  VARCHAR NOT NULL,           -- tactics | openings | endgames | time | ...
    title       VARCHAR NOT NULL,
    details     VARCHAR NOT NULL,
    evidence    VARCHAR NOT NULL,           -- the numbers it was based on
    status      VARCHAR NOT NULL DEFAULT 'open'   -- open | done | dropped
);
"""

FOCUS_AREAS = (
    "tactics",
    "calculation",
    "openings",
    "middlegame",
    "endgames",
    "time_management",
    "decision_making",
    "other",
)
STATUSES = ("open", "done", "dropped")


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    kind: str
    question: str
    answer: str
    model: str
    tool_calls: int
    input_tokens: int
    output_tokens: int


class CoachMemory:
    def __init__(self, path: Path) -> None:
        self.path = path
        with connect(path) as con:
            run(con, SCHEMA)

    def save_session(self, record: SessionRecord) -> None:
        with connect(self.path) as con:
            run(
                con,
                "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    record.session_id,
                    _now(),
                    record.kind,
                    record.question,
                    record.answer,
                    record.model,
                    record.tool_calls,
                    record.input_tokens,
                    record.output_tokens,
                ],
            )

    def recent_sessions(self, limit: int = 10) -> list[dict[str, Any]]:
        with connect(self.path, read_only=True) as con:
            rows = run(
                con,
                """
                SELECT session_id, started_at, kind, question, answer
                FROM sessions ORDER BY started_at DESC LIMIT ?
                """,
                [limit],
            )
        keys = ("session_id", "started_at", "kind", "question", "answer")
        return [dict(zip(keys, r, strict=True)) for r in rows]

    def add_recommendation(
        self,
        *,
        focus_area: str,
        title: str,
        details: str,
        evidence: str,
        session_id: str | None,
    ) -> str:
        if focus_area not in FOCUS_AREAS:
            raise ValueError(f"focus_area must be one of {', '.join(FOCUS_AREAS)}")
        rec_id = uuid.uuid4().hex[:12]
        with connect(self.path) as con:
            run(
                con,
                "INSERT INTO recommendations VALUES (?, ?, ?, ?, ?, ?, ?, 'open')",
                [rec_id, _now(), session_id, focus_area, title, details, evidence],
            )
        return rec_id

    def set_status(self, rec_id: str, status: str) -> bool:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        with connect(self.path) as con:
            rows = run(
                con,
                "UPDATE recommendations SET status = ? WHERE rec_id = ? RETURNING rec_id",
                [status, rec_id],
            )
        return bool(rows)

    def recommendations(self, status: str | None = None) -> list[dict[str, Any]]:
        with connect(self.path, read_only=True) as con:
            rows = run(
                con,
                """
                SELECT rec_id, created_at, focus_area, title, details, evidence, status
                FROM recommendations
                WHERE $status IS NULL OR status = $status
                ORDER BY created_at DESC
                """,
                {"status": status},
            )
        keys = ("rec_id", "created_at", "focus_area", "title", "details", "evidence", "status")
        return [dict(zip(keys, r, strict=True)) for r in rows]


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)
