"""Streamlit entry point. Run via `chesscoach dashboard`."""

from __future__ import annotations

from typing import Any

import streamlit as st

from chesscoach.config import ConfigError
from chesscoach.dashboard import common
from chesscoach.dashboard.views import (
    coach,
    engine,
    explorer,
    mistakes,
    openings,
    opponents,
    overview,
    play,
    progress,
    time_mgmt,
)

st.set_page_config(page_title="ChessCoach", page_icon="♟️", layout="wide")

try:
    cfg = common.get_config()
except ConfigError as exc:
    st.error(f"Configuration error: {exc}")
    st.stop()
if not cfg.paths.db_path.exists():
    st.error("No database yet. Run `chesscoach sync` and then `chesscoach ingest`.")
    st.stop()

flt = common.sidebar_filters()
common.update_button()
PAGES = [
    (overview, "Overview", ":material/insights:", "overview"),
    (openings, "Openings", ":material/menu_book:", "openings"),
    (mistakes, "Mistakes", ":material/report:", "mistakes"),
    (engine, "Engine analysis", ":material/memory:", "engine"),
    (time_mgmt, "Time management", ":material/timer:", "time"),
    (opponents, "Opponents", ":material/groups:", "opponents"),
    (progress, "Progress", ":material/trending_up:", "progress"),
    (explorer, "Game explorer", ":material/search:", "explorer"),
    (play, "Play", ":material/sports_esports:", "play"),
    (coach, "Coach", ":material/school:", "coach"),
]


def _page(view: Any, title: str, icon: str, path: str) -> Any:
    return st.Page(
        lambda: view.render(flt),
        title=title,
        icon=icon,
        url_path=path,
        default=path == "overview",
    )


page = st.navigation([_page(*spec) for spec in PAGES])
page.run()
