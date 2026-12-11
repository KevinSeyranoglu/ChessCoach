"""Openings page: repertoire, results, and whether trouble starts in the opening."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chesscoach.dashboard import theme
from chesscoach.dashboard.common import describe, query, require_analysis
from chesscoach.stats.filters import GameFilter

COLOR_SLOT = {"white": 0, "black": 1}


def render(f: GameFilter) -> None:
    st.title("Openings")
    st.caption(describe(f))
    if not require_analysis():
        return
    min_games = st.select_slider(
        "Minimum games per opening", options=[10, 20, 30, 50, 100], value=30
    )
    df: pd.DataFrame = query("profile.opening_outcomes", f, min_games)
    if not len(df):
        st.info("No opening has that many analysed games in this selection.")
        return
    df = df.assign(over_expected=df["score"] - df["expected"])

    st.subheader("Where does the trouble start?")
    st.caption(
        "Across: your winning chances after move 10 (engine), i.e. how the opening went. "
        "Up: your score minus the Elo-expected score, i.e. how the games ended. "
        "Bottom-left = the opening itself is the problem; bottom-right = a good position "
        "that gets lost later. Bubble size = games. As Black, 45–48% after move 10 is "
        "normal: White's first move is worth about a third of a pawn."
    )
    st.plotly_chart(_quadrant_chart(df), width="stretch", theme=None)

    st.subheader("Repertoire")
    st.dataframe(
        pd.DataFrame(
            {
                "Opening": df["opening_family"],
                "As": df["color"].str.title(),
                "Games": df["games"],
                "Score": df["score"],
                "Vs. expected (pts)": (df["over_expected"] * 100).round(1),
                "Win % after move 10": df["win_pct_after_10"].round(1),
                "Opening move accuracy": df["opening_move_accuracy"].round(1),
            }
        ),
        hide_index=True,
        column_config={"Score": st.column_config.NumberColumn(format="percent")},
    )

    st.subheader("Variations")
    families = list(dict.fromkeys(df["opening_family"]))
    family = st.selectbox("Opening family", families)
    lines: pd.DataFrame = query("profile.opening_lines", f, family, 5)
    if not len(lines):
        st.info("No variation of this opening has 5 or more games.")
        return
    st.caption(
        "Named variations with 5+ games (analysed or not). 95% interval on the score: "
        "small samples are wide, so look for intervals that sit clearly below 50%."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Variation": lines["line"],
                "As": lines["color"].str.title(),
                "Games": lines["games"],
                "W": lines["wins"],
                "D": lines["draws"],
                "L": lines["losses"],
                "Score": lines["score"],
                "95% CI": [
                    f"{lo:.0%}–{hi:.0%}"
                    for lo, hi in zip(lines["ci_low"], lines["ci_high"], strict=True)
                ],
                "Vs. expected (pts)": (lines["over_expected"] * 100).round(1),
                "Your accuracy": lines["my_accuracy"].round(1),
            }
        ),
        hide_index=True,
        column_config={"Score": st.column_config.NumberColumn(format="percent")},
    )


def _quadrant_chart(df: pd.DataFrame) -> go.Figure:
    p = theme.palette()
    fig = go.Figure()
    fig.add_hline(y=0, line={"color": p["baseline"], "width": 1})
    fig.add_vline(x=50, line={"color": p["baseline"], "width": 1})
    biggest = float(df["games"].max())
    for color in ("white", "black"):
        sub = df[df["color"] == color]
        if not len(sub):
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["win_pct_after_10"],
                y=sub["over_expected"] * 100,
                mode="markers",
                name=f"As {color}",
                marker={
                    "color": p["series"][COLOR_SLOT[color]],
                    "size": 10 + 40 * (sub["games"] / biggest) ** 0.5,
                    "opacity": 0.85,
                    "line": {"color": p["surface"], "width": 2},
                },
                customdata=sub[["opening_family", "games", "score"]].to_numpy(),
                hovertemplate=(
                    "%{customdata[0]} (" + color + ")<br>%{customdata[1]:,} games, "
                    "score %{customdata[2]:.0%}<br>After move 10: %{x:.0f}% · "
                    "vs. expected %{y:+.1f} pts<extra></extra>"
                ),
            )
        )
    theme.style(
        fig,
        height=440,
        x_title="Your win % after move 10",
        y_title="Score vs. expected (pts)",
    )
    fig.update_xaxes(ticksuffix="%")
    return fig
