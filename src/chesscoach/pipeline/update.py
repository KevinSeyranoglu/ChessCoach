"""One command for the whole loop: new games in, analysis and reports out.

``run_update`` performs, in order:

1. sync     — download new or changed monthly archives from Chess.com;
2. ingest   — load changed months into DuckDB (incremental);
   fairplay — check new opponents (and recent ones due a re-check) for fair-play bans;
3. analyse  — Stockfish on positions not yet in the cache (only new games, normally);
              this also re-derives move analysis, game accuracy and mistake tags;
4. reports  — rewrite this week's and this month's reports, and finalise last week's and
              last month's if they were written before those periods ended.

Steps are independent where it makes sense: if Chess.com is unreachable the rest still
runs on the data already there, and a failed step is reported, not hidden. A lock file
prevents two updates (say, the timer and a manual run) from overlapping.
"""

from __future__ import annotations

import fcntl
import logging
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from chesscoach.collect import fair_play
from chesscoach.collect.client import ChessComClient
from chesscoach.collect.sync import MonthStatus, sync_games
from chesscoach.config import Config
from chesscoach.db.ingest import ingest
from chesscoach.engine.derive import derive_analysis
from chesscoach.engine.runner import run_analysis
from chesscoach.reports.build import Report, build_report, write_report
from chesscoach.stats.trends import Period, month_of, week_of

log = logging.getLogger(__name__)


class UpdateBusy(RuntimeError):
    """Another update is running."""


@dataclass
class Step:
    name: str
    ok: bool
    seconds: float
    detail: str


@dataclass
class UpdateReport:
    steps: list[Step] = field(default_factory=list)
    new_games: int = 0
    reports: list[Path] = field(default_factory=list)
    latest: Report | None = None  # this week's report

    @property
    def ok(self) -> bool:
        return all(s.ok for s in self.steps)


@contextmanager
def update_lock(cfg: Config) -> Iterator[None]:
    path = cfg.paths.data_dir / "update.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise UpdateBusy("Another `chesscoach update` is running.") from exc
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def run_update(
    cfg: Config,
    *,
    sync: bool = True,
    analyze: bool = True,
    reports: bool = True,
    workers: int | None = None,
    client: ChessComClient | None = None,
    today: date | None = None,
) -> UpdateReport:
    today = today or date.today()
    out = UpdateReport()
    with update_lock(cfg):
        if sync:
            _step(out, "sync", lambda: _sync(cfg, client, out))
        _step(out, "ingest", lambda: _ingest(cfg))
        if sync:
            _step(out, "fairplay", lambda: _fair_play(cfg, client, today))
        if analyze:
            _step(out, "analyse", lambda: _analyse(cfg, workers))
        else:
            _step(out, "derive", lambda: _derive(cfg))
        if reports:
            _step(out, "reports", lambda: _reports(cfg, today, out))
    return out


def _step(out: UpdateReport, name: str, fn: Callable[[], str]) -> None:
    started = time.monotonic()
    try:
        detail, ok = fn(), True
    except Exception as exc:  # one failing step must not stop the others
        log.exception("update step %s failed", name)
        detail, ok = f"{type(exc).__name__}: {exc}", False
    out.steps.append(Step(name, ok, time.monotonic() - started, detail))
    log.info("%s: %s (%s)", name, "ok" if ok else "FAILED", detail)


def _sync(cfg: Config, client: ChessComClient | None, out: UpdateReport) -> str:
    report = sync_games(cfg, client or ChessComClient(cfg.chesscom))
    out.new_games = report.games_downloaded
    if report.failed:
        raise RuntimeError(
            f"{len(report.failed)} month(s) failed: "
            + "; ".join(f"{o.key}: {o.error}" for o in report.failed)
        )
    return (
        f"{report.count(MonthStatus.DOWNLOADED)} month(s) downloaded "
        f"({report.games_downloaded} games in them), "
        f"{report.count(MonthStatus.UNCHANGED)} unchanged"
    )


def _ingest(cfg: Config) -> str:
    report = ingest(cfg)
    return f"{len(report.months_loaded)} month(s) loaded, {report.games} games"


def _fair_play(cfg: Config, client: ChessComClient | None, today: date) -> str:
    report = fair_play.refresh_statuses(
        cfg,
        client or ChessComClient(cfg.chesscom),
        since=today - timedelta(days=fair_play.RECENT_DAYS),
    )
    detail = f"{report.checked} opponent account(s) checked"
    if report.newly_banned:
        detail += f", {len(report.newly_banned)} newly closed for fair play"
    if report.failed:
        raise RuntimeError(f"{detail}; {report.failed} failed")
    return detail


def _analyse(cfg: Config, workers: int | None) -> str:
    report = run_analysis(cfg, workers=workers)
    total = f", {report.derived.games:,} games analysed in total" if report.derived else ""
    return f"{report.positions_analysed:,} new positions evaluated{total}"


def _derive(cfg: Config) -> str:
    derived = derive_analysis(cfg)
    return f"{derived.games:,} games" if derived else "no engine analysis yet"


def _reports(cfg: Config, today: date, out: UpdateReport) -> str:
    this_week, this_month = week_of(today), month_of(today)
    last_week = week_of(this_week.start - timedelta(days=1))
    last_month = month_of(this_month.start - timedelta(days=1))
    for period in (last_month, last_week, this_month, this_week):
        if period.end >= today or _needs_final(cfg, period):
            report = build_report(cfg, period)
            out.reports.append(write_report(cfg, report))
            if period is this_week:
                out.latest = report
    return ", ".join(p.name for p in out.reports) or "all up to date"


def _needs_final(cfg: Config, period: Period) -> bool:
    """A past period's report is final once it was written after the period ended."""
    path = cfg.paths.reports_dir / f"{period.label}.md"
    if not path.exists():
        return True
    return datetime.fromtimestamp(path.stat().st_mtime).date() <= period.end


def describe(report: UpdateReport) -> list[str]:
    lines = [
        f"{'ok    ' if s.ok else 'FAILED'} {s.name:<8} {s.seconds:6.1f}s  {s.detail}"
        for s in report.steps
    ]
    if report.latest is not None:
        lines.append(f"This week: {report.latest.headline}")
        if report.latest.emerging:
            lines.append("Emerging weaknesses: " + ", ".join(report.latest.emerging))
    return lines


def notify(summary: str, body: str, runner: Callable[..., Any] = subprocess.run) -> bool:
    """Desktop notification via notify-send, if available. Never fails the update."""
    exe = shutil.which("notify-send")
    if exe is None:
        return False
    try:
        runner([exe, "--app-name=ChessCoach", summary, body], check=False, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return True
