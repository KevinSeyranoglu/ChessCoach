"""Render every dashboard page headlessly on a small synthetic database."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from chesscoach.config import CONFIG_ENV, Config
from chesscoach.engine.derive import derive_analysis
from tests.conftest import fake_evals, write_cache

APP = Path(__file__).parents[1] / "src" / "chesscoach" / "dashboard" / "app.py"
PAGES = [
    "overview",
    "openings",
    "mistakes",
    "engine",
    "time_mgmt",
    "opponents",
    "progress",
    "explorer",
]


@pytest.fixture
def analysed(ingested: Config, monkeypatch: pytest.MonkeyPatch) -> Config:
    write_cache(ingested, fake_evals(ingested))
    derive_analysis(ingested)
    assert ingested.source is not None
    monkeypatch.setenv(CONFIG_ENV, str(ingested.source))
    return ingested


def test_app_with_navigation_and_sidebar(analysed: Config) -> None:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value == "Overview"


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(analysed: Config, page: str) -> None:
    script = f"""
from chesscoach.dashboard.views import {page}
from chesscoach.stats.filters import GameFilter
{page}.render(GameFilter())
"""
    at = AppTest.from_string(script, default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title, "page should render a title"


def test_explorer_opens_game_from_link(analysed: Config) -> None:
    at = AppTest.from_string(
        "from chesscoach.dashboard.views import explorer\n"
        "from chesscoach.stats.filters import GameFilter\n"
        "explorer.render(GameFilter())\n",
        default_timeout=30,
    )
    at.query_params["game"] = "g1"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Kings Pawn" in " ".join(c.value for c in at.caption) or at.subheader
    assert at.slider[0].value == 7  # opens at the final position of g1 (7 plies)
    at.button[1].click().run()  # previous move
    assert at.slider[0].value == 6


def test_explorer_handles_untagged_moves(analysed: Config) -> None:
    # Step through every position of every test game: moves with and without tags,
    # analysed and not, must all render.
    at = AppTest.from_string(
        "from chesscoach.dashboard.views import explorer\n"
        "from chesscoach.stats.filters import GameFilter\n"
        "explorer.render(GameFilter())\n",
        default_timeout=30,
    )
    for game, plies in (("g1", 7), ("g2", 4), ("g3", 5)):
        at.query_params["game"] = game
        at.run()
        for ply in range(plies, -1, -1):
            at.slider[0].set_value(ply).run()
            assert not at.exception, (game, ply, [e.value for e in at.exception])


def test_coach_page_without_credentials(analysed: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(analysed.paths.data_dir))
    at = AppTest.from_string(
        "from chesscoach.dashboard.views import coach\n"
        "from chesscoach.stats.filters import GameFilter\n"
        "coach.render(GameFilter())\n",
        default_timeout=30,
    )
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "ANTHROPIC_API_KEY" in at.warning[0].value
    assert "Claude Code" in at.info[0].value
    assert any("recommendations" in h.value for h in at.subheader)


def test_update_button_starts_update_in_background(
    analysed: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    calls: list[list[str]] = []

    class FakeProc:
        returncode = 0

        def __init__(self, cmd: list[str], **_: object) -> None:
            calls.append(cmd)

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    button = next(b for b in at.sidebar.button if b.label == "Update data")
    button.click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert calls and calls[0][-1] == "update"
