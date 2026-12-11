"""Opponents page: results by opponent strength, opponents later banned for fair play,
and the people you play most."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chesscoach.dashboard import theme
from chesscoach.dashboard.common import describe, query
from chesscoach.stats import profile as prof
from chesscoach.stats.filters import GameFilter

BAND = 100


def render(f: GameFilter) -> None:
    st.title("Opponents")
    st.caption(describe(f))
    _bands(f)
    _fair_play(f)
    _frequent(f)


def _bands(f: GameFilter) -> None:
    st.subheader("Results by opponent rating")
    bands: pd.DataFrame = query("profile.opponent_bands", f, BAND)
    if not len(bands):
        st.info("No rating band with 10+ games in this selection.")
        return
    st.caption(
        f"Opponents grouped in {BAND}-point bands of their pre-game rating (bands with "
        "10+ games). Dots: your score with 95% interval; dotted line: what Elo predicts "
        "from the actual rating gaps in that band."
    )
    st.plotly_chart(_band_chart(bands), width="stretch", theme=None)
    st.dataframe(
        pd.DataFrame(
            {
                "Opponent rating": [f"{b}–{b + BAND - 1}" for b in bands["band"]],
                "Games": bands["games"],
                "W": bands["wins"],
                "D": bands["draws"],
                "L": bands["losses"],
                "Score": bands["score"],
                "Expected": bands["expected"],
                "Avg. gap (opp - you)": bands["avg_rating_diff"].round(0),
                "Your accuracy": bands["my_accuracy"].round(1),
                "Their accuracy": bands["opp_accuracy"].round(1),
            }
        ),
        hide_index=True,
        column_config={
            "Score": st.column_config.NumberColumn(format="percent"),
            "Expected": st.column_config.NumberColumn(format="percent"),
        },
    )


def _frequent(f: GameFilter) -> None:
    st.subheader("Opponents you have played most")
    min_games = st.select_slider("Minimum games", options=[2, 3, 5, 10], value=3)
    frequent: pd.DataFrame = query("profile.frequent_opponents", f, min_games)
    if not len(frequent):
        st.info("No opponent with that many games in this selection.")
        return
    st.dataframe(
        pd.DataFrame(
            {
                "Opponent": frequent["opponent"],
                "Games": frequent["games"],
                "W": frequent["wins"],
                "D": frequent["draws"],
                "L": frequent["losses"],
                "Score": frequent["score"],
                "Their latest rating": frequent["last_rating"],
                "Last played": frequent["last_played"],
                "Games list": [f"explorer?q={o}" for o in frequent["opponent"]],
            }
        ),
        hide_index=True,
        column_config={
            "Score": st.column_config.NumberColumn(format="percent"),
            "Games list": st.column_config.LinkColumn(
                "Games", display_text="Show games", help="Open in the Game explorer (new tab)"
            ),
        },
    )


def _fair_play(f: GameFilter) -> None:
    st.subheader("Opponents later banned for fair play")
    summary: pd.DataFrame = query("profile.fair_play_summary", f)
    if not len(summary):
        st.info(
            "Not checked yet. Run `chesscoach opponent-status` once (about an hour for "
            "10,000 opponents); `chesscoach update` then keeps it current."
        )
        return
    rows = {bool(r["banned"]): r for _, r in summary.iterrows()}
    banned, rest = rows.get(True), rows.get(False)
    checked = int(summary["players"].sum())
    if banned is None:
        st.success(f"None of the {checked:,} opponents in this selection has been banned.")
        return

    cols = st.columns(4)
    cols[0].metric(
        "Banned players",
        f"{int(banned['players']):,}",
        help=f"Of {checked:,} opponents checked: accounts Chess.com closed for "
        "fair-play violations, at any time after your games.",
    )
    cols[1].metric("Games vs them", f"{int(banned['games']):,}")
    cols[2].metric(
        "Your score",
        f"{banned['score']:.1%}",
        f"{banned['score'] - banned['expected']:+.1%} vs exp.",
        help="Against what the rating gaps predict (exp.).",
    )
    cols[3].metric(
        "Rating",
        f"{int(banned['rating_change']):+,}",
        help="Sum of your rating changes in those (rated) games. Chess.com may have "
        "refunded some of it after the ban.",
    )
    if rest is not None and pd.notna(banned["above_normal"]):
        st.caption(
            f"Their accuracy averaged {banned['above_normal']:+.1f} points against what "
            "your other opponents of the same rating and time control play. "
            f"{banned['share_suspicious']:.0%} of their games were "
            f"{prof.FAIR_PLAY_JUMP:.0f}+ points above that, against "
            f"{rest['share_suspicious']:.0%} for everyone else. A ban can come from games "
            "against other people, so not every game below was played with help."
        )

    games: pd.DataFrame = query("profile.fair_play_games", f)
    st.dataframe(
        pd.DataFrame(
            {
                "Date": games["end_time"].dt.date,
                "Time control": games["time_class"],
                "Opponent": games["opponent"],
                "Their rating": games["opp_pre_elo"],
                "Result": games["my_outcome"],
                "Their accuracy": games["opp_accuracy"].round(1),
                "Above normal": games["above_normal"].round(1),
                "Your accuracy": games["my_accuracy"].round(1),
                "Rating": games["rating_change"],
                "Game": games["url"],
            }
        ),
        hide_index=True,
        column_config={
            "Above normal": st.column_config.NumberColumn(
                help="Their accuracy minus what opponents of that rating normally play"
            ),
            "Rating": st.column_config.NumberColumn(format="%+d"),
            "Game": st.column_config.LinkColumn(display_text="Open on Chess.com"),
        },
    )


def _band_chart(df: pd.DataFrame) -> go.Figure:
    p = theme.palette()
    x = df["band"] + BAND / 2
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["expected"],
            mode="lines",
            name="Expected (Elo)",
            line={"color": p["ink_secondary"], "width": 2, "dash": "dot"},
            hovertemplate="Expected %{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["score"],
            mode="markers",
            name="Your score",
            marker={"color": p["me"], "size": 10, "line": {"color": p["surface"], "width": 2}},
            error_y={
                "type": "data",
                "symmetric": False,
                "array": df["ci_high"] - df["score"],
                "arrayminus": df["score"] - df["ci_low"],
                "color": p["me"],
                "thickness": 2,
                "width": 0,
            },
            customdata=df[["band", "games"]].to_numpy(),
            hovertemplate=(
                "Opponents %{customdata[0]}+ · %{customdata[1]:,} games<br>"
                "Score %{y:.1%}<extra></extra>"
            ),
        )
    )
    theme.style(fig, height=360, x_title="Opponent rating", y_title="Score", y_percent=True)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(range=[0, 1])
    return fig
