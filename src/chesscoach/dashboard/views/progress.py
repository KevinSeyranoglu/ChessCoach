"""Progress page: recent form against earlier form, and trends over time."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chesscoach.dashboard import theme
from chesscoach.dashboard.common import describe, query, require_analysis
from chesscoach.dashboard.views.components import WHO
from chesscoach.stats.filters import GameFilter

ROLLING = 100  # games per rolling window


def render(f: GameFilter) -> None:
    st.title("Progress")
    st.caption(describe(f))
    if not require_analysis():
        return

    st.subheader("Recent form")
    n = st.segmented_control(
        "Compare your last N games with the N before",
        [20, 50, 100, 250],
        default=50,
        key="progress_n",
    )
    n = n or 50
    comp: pd.DataFrame = query("profile.recent_vs_previous", f, n)
    if len(comp) < 2 or int(comp["games"].min()) < n:
        st.info(f"Needs at least {2 * n} analysed games in this selection.")
    else:
        _comparison(comp)

    games: pd.DataFrame = query("profile.accuracy_by_game", f)
    if len(games) < ROLLING:
        st.info(f"Trend charts need at least {ROLLING} analysed games.")
        return
    roll = _rolling(games)

    st.subheader("Accuracy over time")
    st.caption(
        f"Average over a rolling window of {ROLLING} games. Your opponents' line is the "
        "baseline: they were paired at your rating, so a gap that opens up is real progress."
    )
    st.plotly_chart(
        _lines(
            roll,
            [("my_accuracy", "me"), ("opp_accuracy", "opponent")],
            y_title="Game accuracy",
        ),
        width="stretch",
        theme=None,
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Blunders per game")
        st.plotly_chart(
            _lines(roll, [("my_blunders", "me")], y_title="Blunders per game", height=280),
            width="stretch",
            theme=None,
        )
    with right:
        st.subheader("Time trouble")
        st.caption("Share of games where you dropped under 10% of your starting time.")
        st.plotly_chart(
            _lines(
                roll,
                [("time_trouble", "me")],
                y_title="Games in time trouble",
                height=280,
                percent=True,
            ),
            width="stretch",
            theme=None,
        )

    st.subheader("Month by month")
    monthly: pd.DataFrame = query("profile.accuracy_trend", f, 20)
    if len(monthly):
        st.dataframe(
            pd.DataFrame(
                {
                    "Month": monthly["month"].dt.strftime("%Y-%m"),
                    "Games": monthly["games"],
                    "Your accuracy": monthly["my_accuracy"].round(1),
                    "Opponents' accuracy": monthly["opp_accuracy"].round(1),
                    "Your ACPL": monthly["my_acpl"].round(0),
                    "Opponents' ACPL": monthly["opp_acpl"].round(0),
                }
            ),
            hide_index=True,
        )


def _comparison(comp: pd.DataFrame) -> None:
    recent = comp[comp["period"] == "recent"].iloc[0]
    prev = comp[comp["period"] == "previous"].iloc[0]
    st.caption(
        f"Recent: {_day(recent['first_day'])} → {_day(recent['last_day'])} · "
        f"previous: {_day(prev['first_day'])} → {_day(prev['last_day'])}"
    )
    cols = st.columns(5)
    specs = [
        ("Score", "score", "{:.0%}", 100, "pts", "normal"),
        ("Accuracy", "my_accuracy", "{:.1f}", 1, "", "normal"),
        ("Blunders / game", "blunders_per_game", "{:.2f}", 1, "", "inverse"),
        ("Time trouble", "time_trouble_rate", "{:.0%}", 100, "pts", "inverse"),
        ("Avg. opponent", "avg_opp_elo", "{:.0f}", 1, "", "off"),
    ]
    for col, (label, key, fmt, scale, unit, colour) in zip(cols, specs, strict=True):
        change = (float(recent[key]) - float(prev[key])) * scale
        col.metric(
            label,
            fmt.format(recent[key]),
            delta=f"{change:+.1f}{(' ' + unit) if unit else ''}",
            delta_color=colour,  # type: ignore[arg-type]
            help=f"Previous {int(prev['games'])} games: {fmt.format(prev[key])}",
        )


def _day(value: Any) -> str:
    return f"{pd.Timestamp(value):%Y-%m-%d}"


def _rolling(games: pd.DataFrame) -> pd.DataFrame:
    df = games.sort_values("end_time").reset_index(drop=True)
    df["time_trouble"] = (df["my_min_clock"] < 0.1).astype(float)
    cols = ["my_accuracy", "opp_accuracy", "my_blunders", "time_trouble"]
    out = df[cols].rolling(ROLLING).mean()
    out["end_time"] = df["end_time"]
    return out.dropna()


def _lines(
    df: pd.DataFrame,
    series: list[tuple[str, str]],
    *,
    y_title: str,
    height: int = 320,
    percent: bool = False,
) -> go.Figure:
    names = dict(WHO)
    value_fmt = ".0%" if percent else ".2f"
    fig = go.Figure()
    for column, who in series:
        fig.add_trace(
            go.Scatter(
                x=df["end_time"],
                y=df[column],
                mode="lines",
                name=names[who],
                line={"color": theme.who_color(who), "width": 2},
                hovertemplate=f"{names[who]}: %{{y:{value_fmt}}}<extra></extra>",
            )
        )
    theme.style(fig, height=height, y_title=y_title, y_percent=percent, legend=len(series) > 1)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(hoverformat="%b %d, %Y")
    return fig
