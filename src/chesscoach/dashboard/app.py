"""Streamlit entry point. Run via `chesscoach dashboard`."""

from __future__ import annotations

import streamlit as st

from chesscoach.config import ConfigError
from chesscoach.dashboard import common
from chesscoach.dashboard.views import overview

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
page = st.navigation(
    [
        st.Page(
            lambda: overview.render(flt),
            title="Overview",
            icon=":material/insights:",
            url_path="overview",
            default=True,
        ),
    ]
)
page.run()
