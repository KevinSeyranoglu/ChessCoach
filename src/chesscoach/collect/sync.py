"""Incremental download of monthly game archives into ``data/raw/{user}/``.

Each month is stored exactly as the API returned it (``{YYYY}/{MM}.json``) and
recorded in ``manifest.json`` with its ETag, SHA-256 and fetch time. These files
are the source of truth: the DuckDB database is always rebuildable from them.

Incremental rule: a month is final, and never requested again, once we hold a
copy fetched at least ``FINAL_MONTH_GRACE`` after the month ended. Every other
month is re-requested with ``If-None-Match`` so an unchanged one costs a 304.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

from chesscoach.collect.client import ChessComClient, ChessComError, MonthArchive
from chesscoach.config import ChessComConfig, Config

log = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
# Games ending just before midnight UTC can appear in an archive a little late.
FINAL_MONTH_GRACE = timedelta(days=2)


class MonthStatus(StrEnum):
    DOWNLOADED = "downloaded"
    UNCHANGED = "unchanged"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class MonthOutcome:
    key: str
    status: MonthStatus
    games: int = 0
    error: str | None = None


@dataclass
class SyncReport:
    username: str
    outcomes: list[MonthOutcome] = field(default_factory=list)

    def count(self, status: MonthStatus) -> int:
        return sum(1 for o in self.outcomes if o.status is status)

    @property
    def games_downloaded(self) -> int:
        return sum(o.games for o in self.outcomes if o.status is MonthStatus.DOWNLOADED)

    @property
    def failed(self) -> list[MonthOutcome]:
        return [o for o in self.outcomes if o.status is MonthStatus.FAILED]


def raw_month_path(user_dir: Path, year: int, month: int) -> Path:
    return user_dir / f"{year:04d}" / f"{month:02d}.json"


def sync_games(
    cfg: Config,
    client: ChessComClient,
    *,
    now: datetime | None = None,
    force: bool = False,
) -> SyncReport:
    """Bring ``data/raw/{user}`` up to date for the configured month range.

    A failing month is logged and reported but does not stop the others; it is
    simply retried on the next sync. ``force`` re-downloads every month in range.
    """
    username = cfg.chesscom.require_username()
    now = now or datetime.now(UTC)
    user_dir = cfg.paths.raw_dir / username
    manifest = _load_manifest(user_dir, username)

    archives = [a for a in client.list_archives(username) if _in_range(a, cfg.chesscom)]
    log.info("%d monthly archive(s) in range for %s", len(archives), username)

    report = SyncReport(username)
    for archive in archives:
        report.outcomes.append(_sync_month(archive, user_dir, manifest, client, now, force))
        # Saved after every month so an interrupted sync loses no progress.
        _save_manifest(user_dir, manifest)
    return report


def _sync_month(
    archive: MonthArchive,
    user_dir: Path,
    manifest: dict[str, Any],
    client: ChessComClient,
    now: datetime,
    force: bool,
) -> MonthOutcome:
    path = raw_month_path(user_dir, archive.year, archive.month)
    months: dict[str, dict[str, Any]] = manifest["months"]
    entry = months.get(archive.key) if path.is_file() else None

    if entry is not None and not force and _is_final(archive, entry):
        return MonthOutcome(archive.key, MonthStatus.SKIPPED, entry.get("game_count", 0))

    try:
        etag = entry.get("etag") if entry is not None and not force else None
        result = client.fetch_month(archive, etag=etag)
        if result is None:
            assert entry is not None  # a 304 is only possible when we sent an ETag
            entry["fetched_at"] = now.isoformat()
            return MonthOutcome(archive.key, MonthStatus.UNCHANGED, entry.get("game_count", 0))

        games = _count_games(result.content)
        _atomic_write(path, result.content)
    except (ChessComError, ValueError) as exc:
        log.error("Month %s failed: %s", archive.key, exc)
        return MonthOutcome(archive.key, MonthStatus.FAILED, error=str(exc))

    months[archive.key] = {
        "url": archive.url,
        "etag": result.etag,
        "last_modified": result.last_modified,
        "sha256": hashlib.sha256(result.content).hexdigest(),
        "bytes": len(result.content),
        "game_count": games,
        "fetched_at": now.isoformat(),
    }
    log.info("Month %s: %d game(s) downloaded", archive.key, games)
    return MonthOutcome(archive.key, MonthStatus.DOWNLOADED, games)


def _is_final(archive: MonthArchive, entry: dict[str, Any]) -> bool:
    fetched_at = entry.get("fetched_at")
    if not isinstance(fetched_at, str):
        return False
    next_month = date(archive.year + archive.month // 12, archive.month % 12 + 1, 1)
    month_end = datetime(next_month.year, next_month.month, 1, tzinfo=UTC)
    return datetime.fromisoformat(fetched_at) >= month_end + FINAL_MONTH_GRACE


def _in_range(archive: MonthArchive, cfg: ChessComConfig) -> bool:
    first_day = date(archive.year, archive.month, 1)
    if cfg.start_month and first_day < cfg.start_month:
        return False
    return not (cfg.end_month and first_day > cfg.end_month)


def _count_games(content: bytes) -> int:
    """Validate a month payload before it is stored; raises ValueError if unusable."""
    data = json.loads(content)
    games = data.get("games") if isinstance(data, dict) else None
    if not isinstance(games, list):
        raise ValueError("response has no 'games' list")
    return len(games)


def _load_manifest(user_dir: Path, username: str) -> dict[str, Any]:
    path = user_dir / MANIFEST_NAME
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("months"), dict):
                return data
        except ValueError:
            pass
        # Losing the manifest only costs re-downloads; the raw files are rewritten atomically.
        log.warning("Ignoring unreadable manifest %s; months will be re-fetched", path)
    return {"username": username, "months": {}}


def _save_manifest(user_dir: Path, manifest: dict[str, Any]) -> None:
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    _atomic_write(user_dir / MANIFEST_NAME, text.encode("utf-8"))


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(content)
    os.replace(tmp, path)
