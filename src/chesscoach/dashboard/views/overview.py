"""Overview page: headline performance, rating progression, results breakdowns."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chesscoach.dashboard import theme
from chesscoach.dashboard.common import describe, query
from chesscoach.stats.filters import GameFilter
from chesscoach.stats.metrics import (
    DIFF_BUCKET_MAX,
    DIFF_BUCKET_MIN,
    DIFF_BUCKET_WIDTH,
    diff_bucket_label,
)

OUTCOMES = (("wins", "Win", "win"), ("draws", "Draw", "draw"), ("losses", "Loss", "loss"))
REASONS = {
    "checkmated": "Checkmate",
    "resigned": "Resignation",
    "timeout": "Time",
    "abandoned": "Abandoned",
    "stalemate": "Stalemate",
    "repetition": "Repetition",
    "agreed": "Agreement",
    "insufficient": "Insufficient material",
    "timevsinsufficient": "Time vs. insufficient material",
    "50move": "50-move rule",
}
# Buckets with fewer games are hidden from the opponent-strength chart.
MIN_BUCKET_GAMES = 10
# Months with fewer games are left out of the monthly charts.
MIN_MONTH_GAMES = 20


def render(f: GameFilter) -> None:
    st.title("Overview")
    st.caption(describe(f))
    summary: dict[str, Any] = query("summary", f)
    if not summary["games"]:
        st.info("No games match the current filters.")
        return

    _kpis(summary, query("current_ratings", f))

    st.subheader("Rating progression")
    st.plotly_chart(_rating_chart(query("rating_history", f)), width="stretch", theme=None)

    left, right = st.columns(2, gap="large")
    diff = query("results_by", f, "rating_diff", MIN_BUCKET_GAMES)
    by_class = query("results_by", f, "time_class")
    with left:
        st.subheader("Score vs. opponent strength")
        st.caption(
            "Your score against what the Elo formula predicts from pre-game ratings. "
            f"Whiskers: 95% confidence interval. Buckets under {MIN_BUCKET_GAMES} games hidden."
        )
        if len(diff):
            st.plotly_chart(_diff_chart(diff), width="stretch", theme=None)
    with right:
        st.subheader("Results by time control")
        st.caption("Share of games won, drawn and lost.")
        labels = [
            f"{str(k).title()} ({n:,})"
            for k, n in zip(by_class["key"], by_class["games"], strict=True)
        ]
        st.plotly_chart(_wdl_chart(by_class, labels), width="stretch", theme=None)

        st.subheader("Results by colour")
        by_color = query("results_by", f, "color")
        labels = [
            f"{str(k).title()} ({n:,})"
            for k, n in zip(by_color["key"], by_color["games"], strict=True)
        ]
        st.plotly_chart(_wdl_chart(by_color, labels), width="stretch", theme=None)

    st.subheader("How games end")
    reasons = query("end_reasons", f)
    win_col, loss_col = st.columns(2, gap="large")
    for col, outcome, title in (
        (win_col, "win", "When you win"),
        (loss_col, "loss", "When you lose"),
    ):
        with col:
            st.markdown(f"**{title}**")
            sub = reasons[reasons["my_outcome"] == outcome]
            if len(sub):
                st.plotly_chart(_reason_chart(sub, outcome), width="stretch", theme=None)

    st.subheader("Month by month")
    st.caption(f"Months with fewer than {MIN_MONTH_GAMES} games are left out.")
    monthly = query("results_by", f, "month", MIN_MONTH_GAMES)
    if not len(monthly):
        st.info("Not enough games per month in this selection.")
    else:
        st.plotly_chart(_monthly_score_chart(monthly), width="stretch", theme=None)
        st.plotly_chart(_monthly_games_chart(monthly), width="stretch", theme=None)

    with st.expander("Data tables"):
        st.markdown("**Score vs. opponent strength**")
        st.dataframe(_results_table(diff, diff["key"].map(diff_bucket_label)), hide_index=True)
        st.markdown("**By time control**")
        st.dataframe(_results_table(by_class, by_class["key"]), hide_index=True)
        st.markdown("**Monthly**")
        st.dataframe(_results_table(monthly, monthly["key"].dt.strftime("%Y-%m")), hide_index=True)
        st.markdown("**Game length**")
        st.dataframe(query("game_length", f), hide_index=True)
        st.markdown("**Thinking time per move by phase (your moves)**")
        st.dataframe(query("time_by_phase", f), hide_index=True)


def _kpis(s: dict[str, Any], ratings: pd.DataFrame) -> None:
    cols = st.columns(4)
    cols[0].metric("Games", f"{int(s['games']):,}")
    cols[0].caption(f"{int(s['wins']):,} W · {int(s['draws']):,} D · {int(s['losses']):,} L")
    cols[1].metric("Score", f"{s['score']:.1%}", help="Points per game; a draw is half a point.")
    cols[1].caption(f"95% CI {s['ci_low']:.1%} – {s['ci_high']:.1%}")
    cols[2].metric(
        "Vs. expected",
        f"{s['over_expected'] * 100:+.1f} pts",
        help=(
            "Your score minus the Elo-expected score, in percentage points. "
            "Positive means you score more than your rating predicts against these opponents."
        ),
    )
    cols[2].caption(f"Expected {s['expected']:.1%}")
    cols[3].metric("Avg. opponent", f"{s['avg_opp_elo']:.0f}", help="Pre-game rating.")
    cols[3].caption(f"Avg. game length {s['avg_moves']:.0f} moves")

    if len(ratings):
        rating_cols = st.columns(max(len(ratings), 4))
        for col, row in zip(rating_cols, ratings.to_dict("records"), strict=False):
            rating, start_rating = int(row["rating"]), int(row["start_rating"])
            col.metric(
                f"{str(row['time_class']).title()} rating",
                rating,
                delta=rating - start_rating,
                help=(
                    "Rating after your latest game in the selection, and the change "
                    f"across it ({int(row['games']):,} games). Chess.com can adjust "
                    "ratings outside games, so this may differ slightly from your profile."
                ),
            )


def _ordered_classes(classes: list[str]) -> list[str]:
    return sorted(classes, key=lambda tc: theme.TIME_CLASS_SLOT.get(tc, 99))


def _rating_chart(df: pd.DataFrame) -> go.Figure:
    p = theme.palette()
    fig = go.Figure()
    for tc in _ordered_classes(list(df["time_class"].unique())):
        g = df[df["time_class"] == tc]
        name = tc.title()
        fig.add_trace(
            go.Scatter(
                x=g["day"],
                y=g["rating"],
                # A short series would be invisible as a bare line.
                mode="lines" if len(g) > 2 else "lines+markers",
                name=name,
                line={"color": theme.time_class_color(tc), "width": 2},
                customdata=g["games"],
                hovertemplate=f"{name}: %{{y}} (%{{customdata}} games)<extra></extra>",
            )
        )
        last = g.iloc[-1]
        fig.add_annotation(
            x=last["day"],
            y=last["rating"],
            text=f"{name} {int(last['rating'])}",
            showarrow=False,
            xanchor="left",
            xshift=8,
            font={"color": p["ink_secondary"]},
        )
    theme.style(fig, height=360, y_title="Rating")
    fig.update_layout(hovermode="x unified", margin={"r": 110})
    fig.update_xaxes(hoverformat="%b %d, %Y")
    return fig


def _diff_chart(df: pd.DataFrame) -> go.Figure:
    p = theme.palette()
    labels = [diff_bucket_label(int(k)) for k in df["key"]]
    # Numeric x at bucket centres keeps ticks short; the full range is in the hover.
    x = df["key"] + DIFF_BUCKET_WIDTH / 2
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
            text=labels,
            mode="markers",
            name="Your score",
            marker={
                "color": p["series"][0],
                "size": 10,
                "line": {"color": p["surface"], "width": 2},
            },
            error_y={
                "type": "data",
                "symmetric": False,
                "array": df["ci_high"] - df["score"],
                "arrayminus": df["score"] - df["ci_low"],
                "color": p["series"][0],
                "thickness": 2,
                "width": 0,
            },
            customdata=df[["games", "wins", "draws", "losses", "ci_low", "ci_high"]].to_numpy(),
            hovertemplate=(
                "%{text}<br>Score %{y:.1%} (95% CI %{customdata[4]:.1%}–%{customdata[5]:.1%})<br>"
                "%{customdata[0]:,} games: %{customdata[1]:,} W / %{customdata[2]:,} D / "
                "%{customdata[3]:,} L<extra></extra>"
            ),
        )
    )
    theme.style(
        fig, height=380, y_title="Score", x_title="Opponent rating minus yours", y_percent=True
    )
    fig.update_layout(hovermode="x unified")
    centres = list(range(DIFF_BUCKET_MIN, DIFF_BUCKET_MAX + 1, DIFF_BUCKET_WIDTH))
    fig.update_xaxes(
        tickvals=[c + DIFF_BUCKET_WIDTH / 2 for c in centres],
        ticktext=[
            f"< {DIFF_BUCKET_MIN + DIFF_BUCKET_WIDTH:+d}"
            if c == DIFF_BUCKET_MIN
            else f"≥ {DIFF_BUCKET_MAX:+d}"
            if c == DIFF_BUCKET_MAX
            else f"{c + DIFF_BUCKET_WIDTH // 2:+d}"
            for c in centres
        ],
        hoverformat="+d",
    )
    fig.update_yaxes(range=[0, 1])
    return fig


def _wdl_chart(df: pd.DataFrame, labels: list[str]) -> go.Figure:
    p = theme.palette()
    fig = go.Figure()
    for column, name, key in OUTCOMES:
        share = df[column] / df["games"]
        fig.add_trace(
            go.Bar(
                y=labels,
                x=share,
                name=name,
                orientation="h",
                marker={"color": p[key], "line": {"color": p["surface"], "width": 2}},
                # Label wins and losses only, and only where the segment is wide enough.
                text=[f"{v:.0%}" if key != "draw" and v >= 0.08 else "" for v in share],
                textposition="inside",
                insidetextanchor="middle",
                textfont={"color": "#ffffff"},
                customdata=df[column],
                hovertemplate=(
                    f"%{{y}}<br>{name}: %{{x:.1%}} (%{{customdata:,}} games)<extra></extra>"
                ),
            )
        )
    theme.style(fig, height=90 + 44 * len(df))
    fig.update_layout(barmode="stack", bargap=0.35, legend={"traceorder": "normal"})
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def _reason_chart(df: pd.DataFrame, outcome: str) -> go.Figure:
    p = theme.palette()
    top = df.nlargest(5, "games")
    share = top["games"] / df["games"].sum()
    fig = go.Figure(
        go.Bar(
            y=[REASONS.get(r, r) for r in top["end_reason"]],
            x=share,
            orientation="h",
            marker={"color": p[outcome]},
            customdata=top["games"],
            text=[f"{v:.0%}" for v in share],
            textposition="outside",
            textfont={"color": p["ink_secondary"]},
            hovertemplate="%{y}: %{x:.1%} (%{customdata:,} games)<extra></extra>",
        )
    )
    theme.style(fig, height=70 + 40 * len(top), legend=False)
    fig.update_layout(barcornerradius=4, bargap=0.35)
    fig.update_xaxes(tickformat=".0%", range=[0, min(1.0, float(share.max()) * 1.25)])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def _monthly_score_chart(df: pd.DataFrame) -> go.Figure:
    p = theme.palette()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["key"],
            y=df["ci_high"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["key"],
            y=df["ci_low"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=p["band"],
            name="95% CI",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["key"],
            y=df["expected"],
            mode="lines",
            name="Expected (Elo)",
            line={"color": p["ink_secondary"], "width": 2, "dash": "dot"},
            hovertemplate="Expected %{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["key"],
            y=df["score"],
            mode="lines+markers",
            name="Your score",
            line={"color": p["series"][0], "width": 2},
            marker={"size": 8, "line": {"color": p["surface"], "width": 2}},
            customdata=df["games"],
            hovertemplate="Score %{y:.1%} over %{customdata:,} games<extra></extra>",
        )
    )
    theme.style(fig, height=320, y_title="Score", y_percent=True)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(hoverformat="%B %Y", dtick="M1", tickformat="%b %Y")
    return fig


def _monthly_games_chart(df: pd.DataFrame) -> go.Figure:
    p = theme.palette()
    fig = go.Figure(
        go.Bar(
            x=df["key"],
            y=df["games"],
            marker={"color": p["series"][0]},
            hovertemplate="%{x|%B %Y}: %{y:,} games<extra></extra>",
        )
    )
    theme.style(fig, height=200, y_title="Games", legend=False)
    fig.update_layout(barcornerradius=4, bargap=0.3)
    fig.update_xaxes(dtick="M1", tickformat="%b %Y")
    return fig


def _results_table(df: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    if not len(df):
        return pd.DataFrame()
    out = pd.DataFrame(
        {
            "Group": labels.to_numpy(),
            "Games": df["games"],
            "W": df["wins"],
            "D": df["draws"],
            "L": df["losses"],
            "Score": df["score"].round(3),
            "95% CI": [
                f"{lo:.1%}–{hi:.1%}" for lo, hi in zip(df["ci_low"], df["ci_high"], strict=True)
            ],
            "Expected": df["expected"].round(3),
            "Vs. expected (pts)": (df["over_expected"] * 100).round(1),
        }
    )
    return out
