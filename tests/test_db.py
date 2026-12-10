from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chesscoach.cli import app
from chesscoach.config import USERNAME_ENV, Config, load_config
from chesscoach.db import connect
from chesscoach.db.checks import fingerprint, run_checks
from chesscoach.db.ingest import IngestError, ingest
from tests.factories import USER, make_raw_game, write_month


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    path = tmp_path / "config.toml"
    path.write_text(f'[chesscom]\nusername = "{USER}"\n', encoding="utf-8")
    return load_config(path, env={})


@pytest.fixture
def raw_dir(cfg: Config) -> Path:
    jan = [
        make_raw_game("jan-1", start=datetime(2025, 1, 5), clocks=[179, 178, 175, 170]),
        make_raw_game(
            "jan-2",
            moves="d4 d5 c4",
            start=datetime(2025, 1, 6),
            white_result="timeout",
            black_result="win",
        ),
        make_raw_game(
            "jan-3",
            moves="",
            start=datetime(2025, 1, 7),
            white_result="aborted",
            black_result="aborted",
        ),
    ]
    feb = [
        make_raw_game("feb-1", start=datetime(2025, 2, 3)),  # same opening as jan-1
        make_raw_game("feb-2", moves="e4 e4", start=datetime(2025, 2, 4)),  # unparseable
    ]
    write_month(cfg.paths.raw_dir, 2025, 1, jan)
    write_month(cfg.paths.raw_dir, 2025, 2, feb)
    return cfg.paths.raw_dir


def query(cfg: Config, sql: str) -> list[tuple[object, ...]]:
    with connect(cfg.paths.db_path, read_only=True) as con:
        return con.execute(sql).fetchall()


@pytest.mark.usefixtures("raw_dir")
def test_ingest_loads_games_moves_positions(cfg: Config) -> None:
    report = ingest(cfg, workers=1)

    assert report.months_loaded == ["2025-01", "2025-02"]
    assert (report.games, report.errors) == (4, 1)
    assert report.moves == 4 + 3 + 0 + 4
    assert query(cfg, "SELECT game_id FROM games ORDER BY end_time") == [
        ("jan-1",),
        ("jan-2",),
        ("jan-3",),
        ("feb-1",),
    ]
    # jan-1 and feb-1 share every position, so positions are stored once
    assert query(cfg, "SELECT count(*) FROM positions") == [(1 + 4 + 3,)]
    assert query(cfg, "SELECT game_id, error LIKE 'PGN error%' FROM ingest_errors") == [
        ("feb-2", True)
    ]
    assert query(cfg, "SELECT my_outcome FROM games WHERE game_id = 'jan-2'") == [("loss",)]


@pytest.mark.usefixtures("raw_dir")
def test_checks_pass_on_fresh_ingest(cfg: Config) -> None:
    ingest(cfg, workers=1)
    with connect(cfg.paths.db_path, read_only=True) as con:
        results = run_checks(con, cfg)
    assert all(r.ok for r in results), [r for r in results if not r.ok]


@pytest.mark.usefixtures("raw_dir")
def test_reingest_is_incremental(cfg: Config) -> None:
    ingest(cfg, workers=1)
    again = ingest(cfg, workers=1)
    assert (again.months_loaded, again.months_unchanged) == ([], 2)


def test_changed_month_is_replaced_not_duplicated(cfg: Config, raw_dir: Path) -> None:
    ingest(cfg, workers=1)
    feb = [
        make_raw_game("feb-1", start=datetime(2025, 2, 3)),
        make_raw_game("feb-3", start=datetime(2025, 2, 20), moves="c4"),
    ]
    write_month(raw_dir, 2025, 2, feb)

    report = ingest(cfg, workers=1)

    assert report.months_loaded == ["2025-02"]
    assert query(cfg, "SELECT game_id FROM games WHERE source_month = '2025-02' ORDER BY 1") == [
        ("feb-1",),
        ("feb-3",),
    ]
    assert query(cfg, "SELECT count(*) FROM moves WHERE game_id = 'feb-1'") == [(4,)]
    assert query(cfg, "SELECT count(*) FROM ingest_errors") == [(0,)]


def test_rebuild_is_reproducible_and_matches_incremental(cfg: Config, raw_dir: Path) -> None:
    write_month(raw_dir, 2025, 2, [make_raw_game("feb-1", start=datetime(2025, 2, 3))])
    ingest(cfg, workers=1)
    write_month(raw_dir, 2025, 3, [make_raw_game("mar-1", start=datetime(2025, 3, 3), moves="c4")])
    ingest(cfg, workers=1)  # incremental: March appended later

    def current() -> dict[str, tuple[int, int]]:
        with connect(cfg.paths.db_path, read_only=True) as con:
            return fingerprint(con)

    incremental = current()
    ingest(cfg, rebuild=True, workers=2)  # also exercises the process pool
    first = current()
    ingest(cfg, rebuild=True, workers=1)
    assert first == current() == incremental


def test_duplicates_within_and_across_months(cfg: Config) -> None:
    dup = make_raw_game("same", start=datetime(2025, 1, 31, 23, 0))
    write_month(cfg.paths.raw_dir, 2025, 1, [dup, dup])
    write_month(cfg.paths.raw_dir, 2025, 2, [dup])

    report = ingest(cfg, workers=1)

    assert report.duplicates == 2
    assert query(cfg, "SELECT game_id, source_month FROM games") == [("same", "2025-02")]
    assert query(cfg, "SELECT count(*) FROM moves") == [(4,)]


@pytest.mark.usefixtures("raw_dir")
def test_checks_detect_corruption_and_stale_raw(cfg: Config, raw_dir: Path) -> None:
    ingest(cfg, workers=1)
    with connect(cfg.paths.db_path) as con:
        con.execute("DELETE FROM moves WHERE game_id = 'jan-1' AND ply = 2")
    write_month(raw_dir, 2025, 3, [make_raw_game("mar-1", start=datetime(2025, 3, 3))])

    with connect(cfg.paths.db_path, read_only=True) as con:
        failed = {r.name for r in run_checks(con, cfg) if not r.ok}
    assert failed == {"ply_count_matches_moves", "raw_coverage", "ingest_up_to_date"}


@pytest.mark.usefixtures("raw_dir")
def test_outdated_schema_requires_rebuild(cfg: Config) -> None:
    ingest(cfg, workers=1)
    with connect(cfg.paths.db_path) as con:
        con.execute("UPDATE meta SET value = '0' WHERE key = 'schema_version'")
    with pytest.raises(IngestError, match="rebuild"):
        ingest(cfg, workers=1)
    ingest(cfg, rebuild=True, workers=1)  # rebuild recovers


def test_ingest_without_raw_data(cfg: Config) -> None:
    with pytest.raises(IngestError, match="sync"):
        ingest(cfg)


@pytest.mark.usefixtures("raw_dir")
def test_cli_ingest_and_check(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(USERNAME_ENV, raising=False)
    runner = CliRunner()
    args = ["--config", str(cfg.source)]

    result = runner.invoke(app, [*args, "ingest", "--workers", "1"])
    assert result.exit_code == 0, result.output
    assert "games                 4" in result.stdout

    result = runner.invoke(app, [*args, "check"])
    assert result.exit_code == 0, result.output
    assert "FAIL" not in result.stdout
