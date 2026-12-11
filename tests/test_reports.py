"""Trend statistics, period reports, the update pipeline and the schedule."""

from __future__ import annotations

import json
import math
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from chesscoach.cli import app
from chesscoach.coach.memory import CoachMemory
from chesscoach.coach.tools import ToolBox, ToolInputError
from chesscoach.config import Config
from chesscoach.engine.derive import derive_analysis
from chesscoach.pipeline import schedule
from chesscoach.pipeline.update import UpdateBusy, notify, run_update, update_lock
from chesscoach.reports.build import build_report, write_report
from chesscoach.stats import trends
from chesscoach.stats.trends import Period, month_of, week_of
from tests.conftest import fake_evals, write_cache

# --- statistics --------------------------------------------------------------------------


def _poisson_brute(k: int, mu: float) -> float:
    pmf = [math.exp(-mu) * mu**i / math.factorial(i) for i in range(150)]
    return sum(p for p in pmf if p <= pmf[k] * (1 + 1e-9))


@pytest.mark.parametrize(("k", "mu"), [(10, 5.0), (0, 5.0), (5, 5.0), (2, 12.5), (30, 18.0)])
def test_poisson_two_sided_matches_brute_force(k: int, mu: float) -> None:
    assert trends.poisson_two_sided(k, mu) == pytest.approx(_poisson_brute(k, mu), rel=1e-6)


def test_poisson_edge_cases() -> None:
    assert trends.poisson_two_sided(0, 0.0) == 1.0
    assert trends.poisson_two_sided(3, 0.0) == 0.0


def test_welch_and_proportions() -> None:
    assert trends.welch(10, 2, 100, 10, 2, 100) == pytest.approx(1.0)
    # 1 point apart, SE = sqrt(4/100 + 4/100) = 0.283, z = 3.54
    assert trends.welch(11, 2, 100, 10, 2, 100) == pytest.approx(0.0004, abs=0.0001)
    assert trends.welch(1, 0, 1, 2, 0, 1) == 1.0
    assert trends.two_proportions(50, 100, 50, 100) == pytest.approx(1.0)
    assert trends.two_proportions(30, 100, 50, 100) < 0.01
    assert trends.two_proportions(0, 0, 5, 10) == 1.0


def test_periods() -> None:
    week = week_of(date(2026, 12, 10))  # a Thursday
    assert (week.start, week.end, week.label) == (date(2026, 12, 7), date(2026, 12, 13), "2026-W50")
    assert week_of(date(2027, 1, 1)).label == "2026-W53"
    month = month_of(date(2026, 2, 14))
    assert (month.start, month.end, month.label) == (date(2026, 2, 1), date(2026, 2, 28), "2026-02")
    base = month.baseline()
    assert base.end == date(2026, 1, 31) and base.days == trends.BASELINE_DAYS


def _frame(n: int, acc: float, trouble: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "my_score": [0.5] * n,
            "my_accuracy": [acc + (i % 5) for i in range(n)],
            "my_acpl": [50.0] * n,
            "blunders": [2] * n,
            "errors": [4] * n,
            "time_trouble": [i < trouble * n for i in range(n)],
            "timed": [True] * n,
        }
    )


def test_metric_changes_flag_only_clear_differences() -> None:
    changes = {m.name: m for m in trends.metric_changes(_frame(100, 80, 0.1), _frame(400, 70, 0.4))}
    assert changes["Accuracy"].verdict == "better"
    assert changes["Games in time trouble"].verdict == "better"
    assert changes["Blunders per game"].verdict == "no clear change"
    few = {m.name: m for m in trends.metric_changes(_frame(5, 99, 0.0), _frame(400, 70, 0.4))}
    assert few["Accuracy"].verdict == "no clear change"  # too few games to say


def test_pattern_change_flags() -> None:
    assert trends.PatternChange("hung_piece", 20, 40.0, 20.0, 10.0, 0.004).emerging
    assert not trends.PatternChange("hung_piece", 3, 30.0, 10.0, 1.0, 0.01).emerging  # rare
    assert trends.PatternChange("hung_piece", 2, 4.0, 20.0, 10.0, 0.002).improving


# --- reports on the synthetic database ------------------------------------------------------

JAN = Period(date(2025, 1, 1), date(2025, 1, 31), "2025-01")


@pytest.fixture
def analysed(ingested: Config) -> Config:
    write_cache(ingested, fake_evals(ingested))
    derive_analysis(ingested)
    return ingested


def test_report_sections(analysed: Config) -> None:
    CoachMemory(analysed.paths.coach_db_path).add_recommendation(
        focus_area="tactics", title="Blunder check", details="d", evidence="e", session_id=None
    )
    report = build_report(analysed, JAN)
    md = report.markdown
    assert report.games == 3 and report.analysed == 3
    assert md.startswith("# Chess report 2025-01")
    for heading in ("## Results", "## How well you played", "## Mistake patterns", "## Notes"):
        assert heading in md
    assert "**3 games**: 3 won, 0 drawn, 0 lost" in md
    assert "Blunder check" in md and "too early" in md
    assert report.emerging == [] and report.improving == []  # 3 games: nothing flagged
    assert report.headline.startswith("3 games, score 100%")


def test_report_puzzle_solutions_come_last(analysed: Config) -> None:
    md = build_report(analysed, JAN).markdown
    if "## Puzzles" in md:
        assert md.index("## Puzzles") < md.index("## Notes") < md.index("## Solutions")


def test_empty_period(analysed: Config) -> None:
    report = build_report(analysed, month_of(date(2030, 6, 1)))
    assert report.games == 0 and "No games in this period." in report.markdown


def test_write_report(analysed: Config) -> None:
    path = write_report(analysed, build_report(analysed, JAN))
    assert path == analysed.paths.reports_dir / "2025-01.md"
    assert path.read_text(encoding="utf-8").startswith("# Chess report 2025-01")


# --- the update pipeline ----------------------------------------------------------------------


def test_update_without_sync_or_engine(analysed: Config) -> None:
    out = run_update(analysed, sync=False, analyze=False, today=date(2025, 1, 15))
    assert [s.name for s in out.steps] == ["ingest", "derive", "reports"]
    assert out.ok
    names = sorted(p.name for p in out.reports)
    assert names == ["2024-12.md", "2025-01.md", "2025-W02.md", "2025-W03.md"]
    assert out.latest is not None and out.latest.period.label == "2025-W03"


def test_finished_periods_are_not_rewritten(analysed: Config) -> None:
    run_update(analysed, sync=False, analyze=False, today=date(2025, 2, 10))
    again = run_update(analysed, sync=False, analyze=False, today=date(2025, 2, 10))
    # January and last week were written after they ended: final, left alone.
    assert sorted(p.name for p in again.reports) == ["2025-02.md", "2025-W07.md"]


def test_report_written_mid_period_is_finalised_later(analysed: Config) -> None:
    path = analysed.paths.reports_dir / "2025-01.md"
    run_update(analysed, sync=False, analyze=False, today=date(2025, 1, 20))
    stamp = datetime(2025, 1, 20, 12).timestamp()
    os.utime(path, (stamp, stamp))  # as if written on 20 January
    out = run_update(analysed, sync=False, analyze=False, today=date(2025, 2, 3))
    assert path in out.reports


def test_a_failing_step_does_not_stop_the_rest(analysed: Config) -> None:
    class Offline:
        def list_archives(self, *a: Any, **k: Any) -> Any:
            raise OSError("offline")

        player_status = list_archives

    out = run_update(
        analysed,
        analyze=False,
        client=Offline(),  # type: ignore[arg-type]
        today=date(2025, 1, 15),
    )
    assert [s.name for s in out.steps] == ["sync", "ingest", "fairplay", "derive", "reports"]
    assert [s.ok for s in out.steps] == [False, True, False, True, True]
    assert "offline" in out.steps[0].detail and not out.ok


def test_lock_prevents_overlap(analysed: Config) -> None:
    with update_lock(analysed), pytest.raises(UpdateBusy):
        run_update(analysed, sync=False, analyze=False)


def test_notify_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/notify-send")
    assert notify("title", "body", runner=lambda cmd, **kw: calls.append(cmd))
    assert calls[0][-2:] == ["title", "body"]
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert notify("title", "body") is False


# --- schedule --------------------------------------------------------------------------------


def test_schedule_units(analysed: Config, tmp_path: Path) -> None:
    units = schedule.render(analysed, "06:45")
    assert "OnCalendar=*-*-* 06:45:00" in units.timer and "Persistent=true" in units.timer
    assert f"--config {analysed.source} update --notify" in units.service
    assert "Nice=10" in units.service
    with pytest.raises(ValueError):
        schedule.render(analysed, "25:00")

    calls: list[list[str]] = []
    units_dir = tmp_path / "units"
    paths = schedule.install(
        analysed, "06:45", run=lambda cmd, **kw: calls.append(cmd), directory=units_dir
    )
    assert [p.name for p in paths] == ["chesscoach-update.service", "chesscoach-update.timer"]
    assert calls == [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "--now", "chesscoach-update.timer"],
    ]
    removed = schedule.remove(run=lambda cmd, **kw: calls.append(cmd), directory=units_dir)
    assert {p.name for p in removed} == {p.name for p in paths}
    assert not list(units_dir.iterdir())


# --- CLI and coach -------------------------------------------------------------------------


def test_cli_report(analysed: Config) -> None:
    assert analysed.source is not None
    base = ["--config", str(analysed.source)]
    runner = CliRunner()
    shown = runner.invoke(app, [*base, "report", "2025-01", "--print"])
    assert shown.exit_code == 0 and "# Chess report 2025-01" in shown.output
    saved = runner.invoke(app, [*base, "report", "month", "--date", "2025-01-20"])
    assert saved.exit_code == 0 and "2025-01.md" in saved.output
    assert runner.invoke(app, [*base, "report", "fortnight"]).exit_code == 2


def test_coach_get_report(analysed: Config) -> None:
    box = ToolBox(analysed, CoachMemory(analysed.paths.coach_db_path))
    out = json.loads(box.run("get_report", {"period": "2025-01"}))
    assert out["period"] == "2025-01" and "## Results" in out["markdown"]
    with pytest.raises(ToolInputError):
        box.run("get_report", {"period": "yesterday"})
