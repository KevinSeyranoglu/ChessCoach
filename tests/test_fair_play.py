"""Opponents closed for fair play: fetching statuses, the statistics and the page."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta

import pytest
import responses
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from chesscoach.cli import app
from chesscoach.collect.client import API_BASE, ChessComClient, ChessComError
from chesscoach.collect.fair_play import BANNED, NOT_FOUND, StatusReport, refresh_statuses
from chesscoach.config import CONFIG_ENV, Config
from chesscoach.db import connect, run
from chesscoach.db.ingest import ingest
from chesscoach.engine.derive import derive_analysis
from chesscoach.stats import profile
from chesscoach.stats.filters import GameFilter
from tests.conftest import fake_evals, write_cache
from tests.factories import USER, make_raw_game, write_month

NOW = datetime(2025, 3, 1, 12, tzinfo=UTC)
# Opponent -> (account status, date of our game).
OPPONENTS = {
    "Cheater": (BANNED, datetime(2025, 2, 20)),
    "Honest": ("premium", datetime(2025, 2, 21)),
    "Gone": (None, datetime(2025, 2, 22)),
    "OldFriend": ("basic", datetime(2025, 1, 5)),
}


class FakeClient:
    def __init__(self, statuses: dict[str, str | None], fail: frozenset[str] = frozenset()) -> None:
        self.statuses = statuses
        self.fail = fail
        self.asked: list[str] = []

    def player_status(self, username: str) -> str | None:
        self.asked.append(username)
        if username in self.fail:
            raise ChessComError("HTTP 500")
        return self.statuses[username]


def statuses() -> dict[str, str | None]:
    return {name.lower(): status for name, (status, _) in OPPONENTS.items()}


@pytest.fixture
def games(cfg: Config) -> Config:
    raw = [
        make_raw_game(f"g{i}", black=name, start=when, moves="e4 e5 Nf3 Nc6 Bc4 Nf6")
        for i, (name, (_, when)) in enumerate(OPPONENTS.items())
    ]
    raw.append(  # a second, lost game against the cheater
        make_raw_game(
            "g9",
            black="Cheater",
            white_result="resigned",
            black_result="win",
            start=datetime(2025, 2, 23),
            moves="d4 d5 c4 e6",
        )
    )
    write_month(cfg.paths.raw_dir, 2025, 1, [g for g in raw if "2025.01" in g["pgn"]])
    write_month(cfg.paths.raw_dir, 2025, 2, [g for g in raw if "2025.02" in g["pgn"]])
    ingest(cfg, workers=1)
    return cfg


def refresh(cfg: Config, client: FakeClient, **kwargs: int) -> StatusReport:
    return refresh_statuses(cfg, client, now=lambda: NOW, **kwargs)  # type: ignore[arg-type]


def stored(cfg: Config) -> dict[str, str]:
    with connect(cfg.paths.db_path, read_only=True) as con:
        return dict(run(con, "SELECT username, status FROM opponent_status"))


def test_first_run_checks_everyone_newest_first(games: Config) -> None:
    client = FakeClient(statuses())
    report = refresh(games, client)

    assert client.asked == ["cheater", "gone", "honest", "oldfriend"]
    assert report.checked == 4 and report.failed == 0
    assert report.newly_banned == ["cheater"]
    assert stored(games) == {
        "cheater": BANNED,
        "honest": "premium",
        "gone": NOT_FOUND,
        "oldfriend": "basic",
    }


def test_rechecks_only_open_accounts_that_are_due(games: Config) -> None:
    refresh(games, FakeClient(statuses()))

    again = FakeClient(statuses())
    refresh(games, again)
    assert again.asked == []  # everything was checked moments ago

    later = FakeClient({**statuses(), "honest": BANNED})
    report = refresh_statuses(
        games,
        later,  # type: ignore[arg-type]
        since=date(2025, 2, 1),
        now=lambda: NOW + timedelta(days=8),
    )
    # Closed and vanished accounts are final; OldFriend was last played before `since`.
    assert later.asked == ["honest"]
    assert report.newly_banned == ["honest"]
    assert stored(games)["honest"] == BANNED


def test_failures_are_retried_and_limit_leaves_the_rest(games: Config) -> None:
    report = refresh(games, FakeClient(statuses(), fail=frozenset({"gone"})), limit=3)
    assert (report.checked, report.failed, report.remaining) == (2, 1, 1)
    assert set(stored(games)) == {"cheater", "honest"}

    client = FakeClient(statuses())
    refresh(games, client)
    assert client.asked == ["gone", "oldfriend"]


@pytest.fixture
def analysed(games: Config, monkeypatch: pytest.MonkeyPatch) -> Config:
    write_cache(games, fake_evals(games))
    derive_analysis(games)
    assert games.source is not None
    monkeypatch.setenv(CONFIG_ENV, str(games.source))
    return games


def test_summary_and_games(analysed: Config) -> None:
    with connect(analysed.paths.db_path, read_only=True) as con:
        assert profile.fair_play_summary(con, GameFilter()).empty  # not checked yet
    refresh(analysed, FakeClient(statuses()))

    with connect(analysed.paths.db_path, read_only=True) as con:
        summary = profile.fair_play_summary(con, GameFilter()).set_index("banned")
        games = profile.fair_play_games(con, GameFilter())
        rapid = profile.fair_play_summary(con, GameFilter(time_classes=("rapid",)))

    assert summary.loc[True, "players"] == 1 and summary.loc[True, "games"] == 2
    assert (summary.loc[True, "wins"], summary.loc[True, "losses"]) == (1, 1)
    assert summary.loc[False, "players"] == 3
    assert list(games["opponent"]) == ["Cheater", "Cheater"]  # newest first
    assert games["url"].str.startswith("https://www.chess.com/game/live/").all()
    assert rapid.empty  # the filter applies


def page() -> AppTest:
    return AppTest.from_string(
        "from chesscoach.dashboard.views import opponents\n"
        "from chesscoach.stats.filters import GameFilter\n"
        "opponents.render(GameFilter())\n",
        default_timeout=30,
    )


@pytest.fixture
def fresh_config() -> Iterator[None]:
    """The dashboard caches its config per process; don't reuse or leak one."""
    from chesscoach.dashboard.common import get_config

    get_config.clear()
    yield
    get_config.clear()


@pytest.mark.usefixtures("fresh_config")
def test_page_before_and_after_checking(analysed: Config) -> None:
    at = page()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("opponent-status" in i.value for i in at.info)

    refresh(analysed, FakeClient(statuses()))
    at = page()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.metric[0].value == "1"  # one banned opponent
    assert at.metric[1].value == "2"  # two games against them


@pytest.fixture
def rsps() -> Iterator[responses.RequestsMock]:
    with responses.RequestsMock() as mock:
        yield mock


def test_client_player_status(cfg: Config, rsps: responses.RequestsMock) -> None:
    client = ChessComClient(cfg.chesscom, sleep=lambda _: None)
    rsps.get(f"{API_BASE}/player/somebody", json={"status": BANNED})
    rsps.get(f"{API_BASE}/player/nobody", status=404)
    rsps.get(f"{API_BASE}/player/weird", json={"no": "status"})

    assert client.player_status("SomeBody") == BANNED
    assert client.player_status("nobody") is None
    with pytest.raises(ChessComError):
        client.player_status("weird")


def test_cli_opponent_status(games: Config, rsps: responses.RequestsMock) -> None:
    for name, status in statuses().items():
        if status is None:
            rsps.get(f"{API_BASE}/player/{name}", status=404)
        else:
            rsps.get(f"{API_BASE}/player/{name}", json={"status": status})
    assert games.source is not None

    result = CliRunner().invoke(app, ["--config", str(games.source), "opponent-status"])

    assert result.exit_code == 0, result.output
    assert "Checked 4 account(s); 0 failed." in result.stdout
    assert "newly closed for fair play: cheater" in result.stdout
    assert USER not in stored(games)
