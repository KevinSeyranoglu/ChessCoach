from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
import requests
import responses
from requests.adapters import HTTPAdapter
from responses import matchers
from typer.testing import CliRunner

from chesscoach.cli import app
from chesscoach.collect.client import (
    API_BASE,
    ChessComClient,
    ChessComError,
    PlayerNotFoundError,
    parse_archive_url,
)
from chesscoach.collect.sync import MonthStatus, raw_month_path, sync_games
from chesscoach.config import USERNAME_ENV, Config, load_config

USER = "test_user"
ARCHIVES_URL = f"{API_BASE}/player/{USER}/games/archives"
MONTHS = ("2025/01", "2025/02", "2025/03")


def month_url(ym: str) -> str:
    return f"{API_BASE}/player/{USER}/games/{ym}"


def month_body(n_games: int, tag: str = "") -> bytes:
    games = [{"uuid": f"{tag}game-{i}", "pgn": "1. e4 e5 *"} for i in range(n_games)]
    return json.dumps({"games": games}).encode()


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    path = tmp_path / "config.toml"
    path.write_text(
        f'[chesscom]\nusername = "{USER}"\nrequest_delay_s = 0\nmax_retries = 2\n',
        encoding="utf-8",
    )
    return load_config(path, env={})


@pytest.fixture
def sleeps() -> list[float]:
    return []


@pytest.fixture
def client(cfg: Config, sleeps: list[float]) -> ChessComClient:
    return ChessComClient(cfg.chesscom, sleep=sleeps.append)


@pytest.fixture
def rsps() -> Iterator[responses.RequestsMock]:
    with responses.RequestsMock() as mock:
        yield mock


@pytest.fixture
def no_env_user(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(USERNAME_ENV, raising=False)


def add_archives(rsps: responses.RequestsMock, months: tuple[str, ...] = MONTHS) -> None:
    rsps.get(ARCHIVES_URL, json={"archives": [month_url(m) for m in months]})


def user_dir(cfg: Config) -> Path:
    return cfg.paths.raw_dir / USER


def manifest(cfg: Config) -> dict[str, dict[str, object]]:
    data = json.loads((user_dir(cfg) / "manifest.json").read_text())
    months: dict[str, dict[str, object]] = data["months"]
    return months


def test_first_sync_stores_exact_bytes_and_manifest(
    cfg: Config, client: ChessComClient, rsps: responses.RequestsMock
) -> None:
    add_archives(rsps)
    bodies = {m: month_body(i + 1, m) for i, m in enumerate(MONTHS)}
    for m, body in bodies.items():
        rsps.get(month_url(m), body=body, headers={"ETag": f'"etag-{m}"'})

    report = sync_games(cfg, client, now=at("2025-03-15"))

    assert report.count(MonthStatus.DOWNLOADED) == 3
    assert report.games_downloaded == 6
    for m, body in bodies.items():
        year, month = map(int, m.split("/"))
        assert raw_month_path(user_dir(cfg), year, month).read_bytes() == body
    entry = manifest(cfg)["2025-01"]
    assert entry["etag"] == '"etag-2025/01"'
    assert entry["game_count"] == 1
    assert len(str(entry["sha256"])) == 64


def test_second_sync_skips_final_months_and_revalidates_current(
    cfg: Config, client: ChessComClient, rsps: responses.RequestsMock
) -> None:
    add_archives(rsps)
    for m in MONTHS:
        rsps.get(month_url(m), body=month_body(2, m), headers={"ETag": f'"etag-{m}"'})
    sync_games(cfg, client, now=at("2025-03-15"))

    add_archives(rsps)
    rsps.get(
        month_url("2025/03"),
        status=304,
        match=[matchers.header_matcher({"If-None-Match": '"etag-2025/03"'})],
    )
    report = sync_games(cfg, client, now=at("2025-03-20"))

    statuses = {o.key: o.status for o in report.outcomes}
    assert statuses == {
        "2025-01": MonthStatus.SKIPPED,
        "2025-02": MonthStatus.SKIPPED,
        "2025-03": MonthStatus.UNCHANGED,
    }
    assert manifest(cfg)["2025-03"]["fetched_at"] == at("2025-03-20").isoformat()


def test_month_fetched_before_grace_period_is_refetched(
    cfg: Config, client: ChessComClient, rsps: responses.RequestsMock
) -> None:
    add_archives(rsps, ("2025/02",))
    rsps.get(month_url("2025/02"), body=month_body(1), headers={"ETag": '"v1"'})
    sync_games(cfg, client, now=at("2025-03-01T00:30:00"))  # just after the month ended

    add_archives(rsps, ("2025/02",))
    rsps.get(
        month_url("2025/02"),
        body=month_body(2),
        headers={"ETag": '"v2"'},
        match=[matchers.header_matcher({"If-None-Match": '"v1"'})],
    )
    report = sync_games(cfg, client, now=at("2025-03-05"))

    assert report.outcomes[0].status is MonthStatus.DOWNLOADED
    assert report.outcomes[0].games == 2  # the late game was picked up

    add_archives(rsps, ("2025/02",))
    report = sync_games(cfg, client, now=at("2025-03-06"))
    assert report.outcomes[0].status is MonthStatus.SKIPPED  # now final


def test_date_range_limits_requests(
    tmp_path: Path, sleeps: list[float], rsps: responses.RequestsMock
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        f'[chesscom]\nusername = "{USER}"\nrequest_delay_s = 0\n'
        'start_month = "2025-02"\nend_month = "2025-02"\n',
        encoding="utf-8",
    )
    cfg = load_config(path, env={})
    add_archives(rsps)
    rsps.get(month_url("2025/02"), body=month_body(1))

    report = sync_games(cfg, ChessComClient(cfg.chesscom, sleep=sleeps.append))

    assert [o.key for o in report.outcomes] == ["2025-02"]
    assert len(rsps.calls) == 2


def test_force_ignores_cache(
    cfg: Config, client: ChessComClient, rsps: responses.RequestsMock
) -> None:
    add_archives(rsps, ("2025/01",))
    rsps.get(month_url("2025/01"), body=month_body(1), headers={"ETag": '"v1"'})
    sync_games(cfg, client, now=at("2025-03-15"))

    add_archives(rsps, ("2025/01",))
    rsps.get(month_url("2025/01"), body=month_body(1))
    report = sync_games(cfg, client, now=at("2025-03-16"), force=True)

    assert report.outcomes[0].status is MonthStatus.DOWNLOADED
    assert "If-None-Match" not in rsps.calls[-1].request.headers


def test_deleted_raw_file_is_redownloaded(
    cfg: Config, client: ChessComClient, rsps: responses.RequestsMock
) -> None:
    add_archives(rsps, ("2025/01",))
    rsps.get(month_url("2025/01"), body=month_body(1), headers={"ETag": '"v1"'})
    sync_games(cfg, client, now=at("2025-03-15"))
    raw_month_path(user_dir(cfg), 2025, 1).unlink()

    add_archives(rsps, ("2025/01",))
    rsps.get(month_url("2025/01"), body=month_body(1))
    report = sync_games(cfg, client, now=at("2025-03-16"))

    assert report.outcomes[0].status is MonthStatus.DOWNLOADED
    assert "If-None-Match" not in rsps.calls[-1].request.headers


def test_429_honours_retry_after(
    cfg: Config, client: ChessComClient, sleeps: list[float], rsps: responses.RequestsMock
) -> None:
    add_archives(rsps, ("2025/01",))
    rsps.get(month_url("2025/01"), status=429, headers={"Retry-After": "7"})
    rsps.get(month_url("2025/01"), body=month_body(1))

    report = sync_games(cfg, client, now=at("2025-03-15"))

    assert report.outcomes[0].status is MonthStatus.DOWNLOADED
    assert 7.0 in sleeps


def test_connection_error_is_retried(
    cfg: Config, client: ChessComClient, rsps: responses.RequestsMock
) -> None:
    add_archives(rsps, ("2025/01",))
    rsps.get(month_url("2025/01"), body=requests.ConnectionError("reset"))
    rsps.get(month_url("2025/01"), body=month_body(1))

    report = sync_games(cfg, client, now=at("2025-03-15"))

    assert report.outcomes[0].status is MonthStatus.DOWNLOADED


def test_persistent_failure_fails_one_month_only(
    cfg: Config, client: ChessComClient, rsps: responses.RequestsMock
) -> None:
    add_archives(rsps)
    rsps.get(month_url("2025/01"), body=month_body(1))
    for _ in range(3):  # max_retries=2 -> 3 attempts
        rsps.get(month_url("2025/02"), status=503)
    rsps.get(month_url("2025/03"), body=month_body(1))

    report = sync_games(cfg, client, now=at("2025-03-15"))

    assert [o.key for o in report.failed] == ["2025-02"]
    assert report.count(MonthStatus.DOWNLOADED) == 2
    assert not raw_month_path(user_dir(cfg), 2025, 2).exists()
    assert "2025-02" not in manifest(cfg)


def test_invalid_payload_is_not_stored(
    cfg: Config, client: ChessComClient, rsps: responses.RequestsMock
) -> None:
    add_archives(rsps, ("2025/01",))
    rsps.get(month_url("2025/01"), body=b"<html>maintenance</html>")

    report = sync_games(cfg, client, now=at("2025-03-15"))

    assert report.outcomes[0].status is MonthStatus.FAILED
    assert not raw_month_path(user_dir(cfg), 2025, 1).exists()


def test_unknown_player(cfg: Config, client: ChessComClient, rsps: responses.RequestsMock) -> None:
    rsps.get(ARCHIVES_URL, status=404)
    with pytest.raises(PlayerNotFoundError):
        sync_games(cfg, client)


def test_requests_are_throttled(cfg: Config, rsps: responses.RequestsMock) -> None:
    sleeps: list[float] = []
    slow = ChessComClient(
        replace(cfg.chesscom, request_delay_s=1.5), sleep=sleeps.append, monotonic=lambda: 100.0
    )
    add_archives(rsps, ("2025/01",))
    rsps.get(month_url("2025/01"), body=month_body(1))

    sync_games(cfg, slow, now=at("2025-03-15"))

    assert sleeps == [1.5]  # no wait before the first request, full delay before the second


def test_ipv4_only_binds_ipv4_source_address(cfg: Config) -> None:
    client = ChessComClient(replace(cfg.chesscom, ipv4_only=True))
    adapter = client._session.get_adapter(API_BASE)
    assert isinstance(adapter, HTTPAdapter)
    assert adapter.poolmanager.connection_pool_kw["source_address"] == ("0.0.0.0", 0)


def test_parse_archive_url_rejects_garbage() -> None:
    with pytest.raises(ChessComError):
        parse_archive_url("https://example.test/not-an-archive")


@pytest.mark.usefixtures("no_env_user")
def test_cli_sync_reports_summary(cfg: Config, rsps: responses.RequestsMock) -> None:
    add_archives(rsps, ("2025/01",))
    rsps.get(month_url("2025/01"), body=month_body(3))

    result = CliRunner().invoke(app, ["--config", str(cfg.source), "sync"])

    assert result.exit_code == 0, result.output
    assert "downloaded    1  (3 games)" in result.stdout


@pytest.mark.usefixtures("no_env_user")
def test_cli_sync_unknown_player_exits_1(cfg: Config, rsps: responses.RequestsMock) -> None:
    rsps.get(ARCHIVES_URL, status=404)

    result = CliRunner().invoke(app, ["--config", str(cfg.source), "sync"])

    assert result.exit_code == 1
    assert "not found" in result.output


@pytest.mark.usefixtures("no_env_user")
def test_cli_sync_rejects_inverted_range(cfg: Config) -> None:
    result = CliRunner().invoke(
        app, ["--config", str(cfg.source), "sync", "--from", "2025-05", "--to", "2025-01"]
    )
    assert result.exit_code == 2
