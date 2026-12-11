"""Mistakes page: what kind of errors cost the most, where, and real examples."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chesscoach.dashboard import theme
from chesscoach.dashboard.common import describe, query, require_analysis
from chesscoach.dashboard.views.components import (
    explorer_link_config,
    explorer_url,
    me_vs_opp_bars,
)
from chesscoach.patterns.tags import TAGS
from chesscoach.stats.filters import GameFilter

TAG_LABELS = {
    "missed_mate": "Missed mate",
    "allowed_mate": "Allowed mate",
    "hung_piece": "Hung a piece",
    "losing_exchange": "Losing exchange",
    "allowed_fork": "Allowed a fork",
    "missed_material": "Missed winning material",
    "missed_tactic": "Missed a forcing only-move",
    "tactical_other": "Other tactical error",
    "quiet_mistake": "Quiet (positional) mistake",
}
PHASES = {"opening": "Opening", "middlegame": "Middlegame", "endgame": "Endgame"}


def render(f: GameFilter) -> None:
    st.title("Mistakes")
    st.caption(describe(f))
    if not require_analysis():
        return
    weak: pd.DataFrame = query("profile.weaknesses", f)
    if not len(weak):
        st.info("No analysed games match the current filters.")
        return
    summary: pd.DataFrame = query("profile.accuracy_summary", f)
    total = summary.iloc[-1]
    cols = st.columns(3)
    for col, key, label in (
        (cols[0], "blunders", "Blunders per game"),
        (cols[1], "mistakes", "Mistakes per game"),
        (cols[2], "inaccuracies", "Inaccuracies per game"),
    ):
        mine, theirs = float(total[f"my_{key}"]), float(total[f"opp_{key}"])
        col.metric(
            label,
            f"{mine:.2f}",
            delta=f"{mine - theirs:+.2f} vs. opponents",
            delta_color="inverse",
            help=f"Your opponents in the same games: {theirs:.2f}.",
        )

    st.subheader("Your costliest mistake patterns")
    st.caption(
        "Mistakes and blunders grouped by what went wrong on the board, ranked by the "
        "winning chances they cost you per game. 'Vs. opponents' compares how often you "
        "make each one with how often your opponents (paired at your rating) do."
    )
    st.plotly_chart(_impact_chart(weak), width="stretch", theme=None)
    st.dataframe(
        pd.DataFrame(
            {
                "Pattern": weak["tag"].map(TAG_LABELS),
                "Per 100 games (you)": weak["per_100_games"].round(1),
                "Per 100 games (opponents)": weak["opp_per_100_games"].round(1),
                "Vs. opponents": weak["vs_opponents"].round(2),
                "Avg. win % lost": weak["avg_win_pct_lost"].round(1),
                "Win % lost per game": weak["win_pct_per_game"].round(2),
                "Decided losses": weak["decided_losses"],
                "What it means": weak["tag"].map(TAGS),
            }
        ),
        hide_index=True,
        column_config={
            "Vs. opponents": st.column_config.NumberColumn(
                help="Your rate divided by your opponents'. Above 1 = you do it more often."
            ),
            "Decided losses": st.column_config.NumberColumn(
                help="Lost games whose single worst move of yours had this pattern."
            ),
        },
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("When in the game")
        phases: pd.DataFrame = query("profile.errors_by_phase", f)
        st.caption("Mistakes and blunders per 100 moves, by game phase.")
        st.plotly_chart(
            me_vs_opp_bars(
                phases,
                "phase",
                "errors_per_100",
                value_title="Errors per 100 moves",
                labels=PHASES,
            ),
            width="stretch",
            theme=None,
        )
    with right:
        st.subheader("Winning and losing positions")
        conv: pd.DataFrame = query("profile.conversion", f)
        st.caption(
            "Games where a side reached 80%+ winning chances (about +4) and how they ended; "
            "and games where it fell to 20% or less and how often it was saved."
        )
        st.plotly_chart(
            me_vs_opp_bars(
                conv.assign(situation=conv["situation"].str.capitalize()),
                "situation",
                "score",
                value_title="Score from there",
                percent=True,
            ),
            width="stretch",
            theme=None,
        )

    st.subheader("Examples from your games")
    options = [t for t in weak["tag"] if t in TAG_LABELS]
    tag = st.selectbox("Pattern", options, format_func=lambda t: TAG_LABELS[t])
    ex: pd.DataFrame = query("explore.tag_examples", f, tag, 25)
    if not len(ex):
        st.info("No examples in this selection.")
        return
    st.dataframe(
        pd.DataFrame(
            {
                "Date": ex["end_time"].dt.date,
                "Time": ex["time_class"].str.title(),
                "Opponent": ex["opponent"],
                "Result": ex["my_outcome"].str.title(),
                "Move": ex["move_number"],
                "Played": ex["san"],
                "Engine line": ex["best_line"],
                "Win % lost": ex["win_loss"].round(0),
                "Game": [explorer_url(g) for g in ex["game_id"]],
            }
        ),
        hide_index=True,
        column_config={"Game": explorer_link_config()},
    )


def _impact_chart(weak: pd.DataFrame) -> go.Figure:
    p = theme.palette()
    df = weak.iloc[::-1]  # largest at the top
    labels = df["tag"].map(TAG_LABELS)
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=df["win_pct_per_game"],
            orientation="h",
            marker={"color": p["me"]},
            text=[f"{v:.1f}" for v in df["win_pct_per_game"]],
            textposition="outside",
            textfont={"color": p["ink_secondary"]},
            customdata=df[["per_100_games", "vs_opponents", "decided_losses"]].to_numpy(),
            hovertemplate=(
                "%{y}<br>%{x:.2f} win-% points lost per game<br>"
                "%{customdata[0]:.1f} per 100 games · %{customdata[1]:.2f}x opponents' rate"
                "<br>%{customdata[2]:,} decided losses<extra></extra>"
            ),
        )
    )
    theme.style(fig, height=80 + 36 * len(df), x_title="Win-% points lost per game", legend=False)
    fig.update_layout(barcornerradius=4, bargap=0.3)
    fig.update_xaxes(range=[0, float(df["win_pct_per_game"].max()) * 1.15])
    fig.update_yaxes(showgrid=False)
    return fig
