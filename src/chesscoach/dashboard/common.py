"""Shared dashboard plumbing: config, cached read-only queries, the filter sidebar.

Each query opens a short-lived read-only connection instead of holding one open:
DuckDB allows a single writer per file, and a long-lived reader would block
`chesscoach ingest` from updating the database while the dashboard is running.
Cached results are keyed on the database file's modification time, so they
refresh automatically after an ingest.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import streamlit as st

from chesscoach.config import Config, load_config
from chesscoach.db import connect
from chesscoach.pipeline.update import UpdateBusy, update_lock
from chesscoach.stats import explore, profile, queries
from chesscoach.stats.filters import GameFilter

PERIODS: dict[str, int | None] = {
    "All time": None,
    "Last 30 days": 30,
    "Last 90 days": 90,
    "Last 12 months": 365,
    "Custom range": -1,
}
ALL_OPENINGS = "All openings"
_MODULES = {"queries": queries, "profile": profile, "explore": explore}


@st.cache_resource
def get_config() -> Config:
    return load_config()


def _stamp(db_path: Path) -> float:
    wal = db_path.with_name(db_path.name + ".wal")
    stamps = [p.stat().st_mtime for p in (db_path, wal) if p.exists()]
    return max(stamps) if stamps else 0.0


@st.cache_data(show_spinner=False, max_entries=512)
def _cached(name: str, db_path: str, stamp: float, args: tuple[Any, ...]) -> Any:
    del stamp  # part of the cache key only
    module, _, func = name.rpartition(".")
    with connect(Path(db_path), read_only=True) as con:
        return getattr(_MODULES[module or "queries"], func)(con, *args)


def query(name: str, *args: Any) -> Any:
    """Run ``stats.<module>.<func>(con, *args)`` with caching.

    ``name`` is ``func`` (from ``stats.queries``) or ``profile.func`` / ``explore.func``.
    """
    db_path = get_config().paths.db_path
    try:
        return _cached(name, str(db_path), _stamp(db_path), args)
    except duckdb.IOException:
        st.warning("The database is being updated. Refresh in a moment.")
        st.stop()


def sidebar_filters() -> GameFilter:
    opts: dict[str, Any] = query("filter_options")
    first: date = opts["first_day"]
    last: date = opts["last_day"]

    with st.sidebar:
        st.header("Filters")
        period = st.selectbox(
            "Period", list(PERIODS), key="f_period", help="Relative to your most recent game."
        )
        start: date | None = None
        end: date | None = None
        days = PERIODS[period]
        if days == -1:
            picked = st.date_input(
                "Date range", value=(first, last), min_value=first, max_value=last, key="f_dates"
            )
            if isinstance(picked, tuple) and len(picked) == 2:
                start, end = picked
        elif days is not None:
            start, end = max(first, last - timedelta(days=days - 1)), last

        all_classes: list[str] = opts["time_classes"]
        classes = st.multiselect("Time control", all_classes, default=all_classes, key="f_classes")
        color = st.segmented_control(
            "Colour", ["Both", "White", "Black"], default="Both", key="f_color"
        )
        lo_bound, hi_bound = int(opts["opp_elo_min"]), int(opts["opp_elo_max"])
        hi_bound = max(hi_bound, lo_bound + 25)  # a slider needs two distinct ends
        lo, hi = st.slider(
            "Opponent rating (pre-game)",
            lo_bound,
            hi_bound,
            (lo_bound, hi_bound),
            step=25,
            key="f_opp",
        )
        family = st.selectbox("Opening", [ALL_OPENINGS, *opts["opening_families"]], key="f_opening")
        rated = st.toggle("Rated games only", key="f_rated")

    if not classes:
        st.sidebar.warning("Select at least one time control.")
        classes = ["(none)"]
    return GameFilter(
        start=start,
        end=end,
        time_classes=() if set(classes) == set(all_classes) else tuple(classes),
        color=color.lower() if color in ("White", "Black") else None,
        opp_elo_min=lo if lo > lo_bound else None,
        opp_elo_max=hi if hi < hi_bound else None,
        opening_family=None if family == ALL_OPENINGS else family,
        rated_only=rated,
    )


def _update_running(cfg: Config) -> bool:
    proc: subprocess.Popen[bytes] | None = st.session_state.get("update_proc")
    if proc is not None and proc.poll() is None:
        return True  # started here; may not have taken the lock yet
    try:
        with update_lock(cfg):
            return False
    except UpdateBusy:
        return True  # the daily timer or a terminal run


@st.fragment(run_every="5s")
def _update_status(cfg: Config) -> None:
    if _update_running(cfg):
        st.info("Updating your games… the pages refresh when it is done.")
        return
    proc: subprocess.Popen[bytes] | None = st.session_state.pop("update_proc", None)
    if proc is not None:
        st.session_state["update_result"] = proc.returncode
        st.rerun()  # whole app, so every page reads the new data


def update_button() -> None:
    """Sidebar button that runs `chesscoach update` in the background."""
    cfg = get_config()
    log = cfg.paths.data_dir / "update.log"
    with st.sidebar:
        st.divider()
        running = _update_running(cfg)
        if st.button(
            "Update data",
            icon=":material/sync:",
            disabled=running,
            use_container_width=True,
            help="Download new games, analyse them and refresh the reports.",
        ):
            with log.open("w") as fh:
                # Own session: the update keeps going if the tab or dashboard closes.
                st.session_state["update_proc"] = subprocess.Popen(
                    [str(Path(sys.executable).with_name("chesscoach")), "update"],
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            st.session_state.pop("update_result", None)
            running = True
        if running:
            _update_status(cfg)
        elif "update_result" in st.session_state:
            ok = st.session_state["update_result"] == 0
            (st.success if ok else st.error)("Update finished." if ok else "Update had problems.")
            if log.exists():
                with st.expander("Details"):
                    st.code(log.read_text()[-3000:], language=None)


def describe(f: GameFilter) -> str:
    parts = []
    if f.start or f.end:
        parts.append(f"{f.start or '…'} → {f.end or '…'}")
    if f.time_classes:
        parts.append(", ".join(f.time_classes))
    if f.color:
        parts.append(f"as {f.color}")
    if f.opp_elo_min is not None or f.opp_elo_max is not None:
        parts.append(f"opponents {f.opp_elo_min or '…'}–{f.opp_elo_max or '…'}")
    if f.opening_family:
        parts.append(f.opening_family)
    if f.rated_only:
        parts.append("rated only")
    return " · ".join(parts) if parts else "All standard games"


@st.cache_data(show_spinner=False)
def _analysed(db_path: str, stamp: float) -> bool:
    del stamp
    with connect(Path(db_path), read_only=True) as con:
        tables = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
    return "game_accuracy" in tables


def require_analysis() -> bool:
    """True if engine analysis exists; otherwise explain how to create it."""
    db_path = get_config().paths.db_path
    if _analysed(str(db_path), _stamp(db_path)):
        return True
    st.info("This page needs engine analysis. Run `chesscoach analyze` first.")
    return False
