"""Time management page: how the clock is spent and what time trouble costs."""

from __future__ import annotations

import dataclasses

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chesscoach.dashboard import theme
from chesscoach.dashboard.common import describe, query, require_analysis
from chesscoach.dashboard.views.components import WHO, me_vs_opp_bars
from chesscoach.stats.filters import GameFilter


def render(f: GameFilter) -> None:
    st.title("Time management")
    st.caption(f"{describe(f)} · daily games have no clock and are left out.")
    if not require_analysis():
        return
    trouble: pd.DataFrame = query("profile.time_trouble", f)
    if not len(trouble):
        st.info("No timed, analysed games match the current filters.")
        return

    st.subheader("How often you get into time trouble")
    st.caption("Time trouble = under 10% of the starting time left at some point in the game.")
    cols = st.columns(len(trouble))
    for col, row in zip(cols, trouble.to_dict("records"), strict=True):
        mine, theirs = row["my_trouble_rate"], row["opp_trouble_rate"]
        col.metric(
            f"{str(row['time_class']).title()} ({row['games']:,} games)",
            f"{mine:.0%} of games",
            delta=f"{(mine - theirs) * 100:+.0f} pts vs. opponents",
            delta_color="inverse",
            help=f"Your opponents: {theirs:.0%}.",
        )
        if pd.notna(row["score_in_my_trouble"]):
            col.caption(
                f"Score {row['score_in_my_trouble']:.0%} in those games vs "
                f"{row['score_otherwise']:.0%} otherwise · lost on time {row['lost_on_time']:,}, "
                f"won on time {row['won_on_time']:,}"
            )

    st.subheader("Clock usage through the game")
    classes = list(trouble["time_class"])
    tc = st.segmented_control(
        "Time control", classes, default=classes[0], format_func=str.title, key="clock_tc"
    )
    tc = tc or classes[0]
    curve: pd.DataFrame = query("profile.clock_curve", dataclasses.replace(f, time_classes=(tc,)))
    st.caption(
        "Median share of the starting time left after each move (moves reached by at "
        "least 30 games). A curve that drops faster means time spent earlier."
    )
    st.plotly_chart(_clock_chart(curve), width="stretch", theme=None)

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Errors vs. clock left")
        st.caption("Mistakes and blunders per 100 moves by the clock before the move.")
        clock: pd.DataFrame = query("profile.errors_by_clock", f)
        st.plotly_chart(
            me_vs_opp_bars(
                clock.assign(clock_left=clock["clock_left"].str[3:]),
                "clock_left",
                "errors_per_100",
                value_title="Errors per 100 moves",
            ),
            width="stretch",
            theme=None,
        )
        moves_in_trouble = clock[clock["clock_left"].str.startswith("4")]
        if len(moves_in_trouble) == 2:
            mine = int(moves_in_trouble[moves_in_trouble["who"] == "me"]["moves"].iloc[0])
            theirs = int(moves_in_trouble[moves_in_trouble["who"] == "opponent"]["moves"].iloc[0])
            st.caption(f"Moves played with under 10% left: you {mine:,}, opponents {theirs:,}.")
    with right:
        st.subheader("Errors vs. thinking time")
        st.caption(
            "Outside time trouble and the opening, by time spent on the move (share of "
            "starting time). Correlation, not cause: hard positions take longer *and* go "
            "wrong more often."
        )
        think: pd.DataFrame = query("profile.errors_by_think_time", f)
        st.plotly_chart(
            me_vs_opp_bars(
                think.assign(think_time=think["think_time"].str[3:]),
                "think_time",
                "errors_per_100",
                value_title="Errors per 100 moves",
            ),
            width="stretch",
            theme=None,
        )

    with st.expander("Thinking time by phase (your moves)"):
        st.dataframe(query("time_by_phase", f), hide_index=True)


def _clock_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for who, name in WHO:
        sub = df[df["who"] == who]
        fig.add_trace(
            go.Scatter(
                x=sub["move_number"],
                y=sub["clock_share"],
                mode="lines",
                name=name,
                line={"color": theme.who_color(who), "width": 2},
                customdata=sub["moves"],
                hovertemplate=(
                    f"{name} after move %{{x}}: %{{y:.0%}} left (%{{customdata:,}} games)"
                    "<extra></extra>"
                ),
            )
        )
    theme.style(fig, height=320, x_title="Move number", y_title="Clock left", y_percent=True)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(range=[0, 1.02])
    return fig
