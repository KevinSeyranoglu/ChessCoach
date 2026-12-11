"""Engine analysis page: accuracy and move quality, and one game move by move."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chesscoach.dashboard import theme
from chesscoach.dashboard.common import describe, query, require_analysis
from chesscoach.dashboard.views.components import (
    WHO,
    eval_chart,
    explorer_url,
    me_vs_opp_bars,
)
from chesscoach.stats.filters import GameFilter

RECENT_GAMES = 100


def render(f: GameFilter) -> None:
    st.title("Engine analysis")
    st.caption(
        f"{describe(f)} · Stockfish evaluations; accuracy is Lichess's game-accuracy formula."
    )
    if not require_analysis():
        return
    summary: pd.DataFrame = query("profile.accuracy_summary", f)
    if not len(summary):
        st.info("No analysed games match the current filters.")
        return
    total = summary.iloc[-1]
    cols = st.columns(4)
    cols[0].metric("Analysed games", f"{int(total['games']):,}")
    cols[1].metric(
        "Your accuracy",
        f"{total['my_accuracy']:.1f}",
        delta=f"{total['my_accuracy'] - total['opp_accuracy']:+.1f} vs. opponents",
    )
    cols[2].metric(
        "Avg. centipawn loss",
        f"{total['my_acpl']:.0f}",
        delta=f"{total['my_acpl'] - total['opp_acpl']:+.0f} vs. opponents",
        delta_color="inverse",
        help="Average loss per move in hundredths of a pawn (clamped at ±10 pawns).",
    )
    cols[3].metric("Opponents' accuracy", f"{total['opp_accuracy']:.1f}")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Move quality")
        st.caption("Share of moves in each class, by win-probability lost.")
        st.plotly_chart(
            _quality_chart(query("profile.quality_distribution", f)), width="stretch", theme=None
        )
        st.subheader("Accuracy by time control")
        by_class = summary[summary["time_class"] != "all"]
        long = pd.concat(
            [
                by_class.assign(who="me", acc=by_class["my_accuracy"]),
                by_class.assign(who="opponent", acc=by_class["opp_accuracy"]),
            ]
        )
        long["label"] = [
            f"{tc.title()} ({n:,})" for tc, n in zip(long["time_class"], long["games"], strict=True)
        ]
        st.plotly_chart(
            me_vs_opp_bars(long, "label", "acc", value_title="Game accuracy", height=300),
            width="stretch",
            theme=None,
        )
    with right:
        st.subheader("How accurate are your games?")
        games: pd.DataFrame = query("profile.accuracy_by_game", f)
        st.caption("Distribution of game accuracy, yours vs. your opponents'.")
        st.plotly_chart(_distribution_chart(games), width="stretch", theme=None)
        st.subheader("Accuracy by result")
        st.caption("Your average accuracy in games you won, drew and lost.")
        by_result = (
            games.groupby("my_outcome")[["my_accuracy", "opp_accuracy"]]
            .mean()
            .reindex(["win", "draw", "loss"])
        ).dropna(how="all")
        long = pd.concat(
            [
                pd.DataFrame(
                    {"who": "me", "outcome": by_result.index, "acc": by_result["my_accuracy"]}
                ),
                pd.DataFrame(
                    {
                        "who": "opponent",
                        "outcome": by_result.index,
                        "acc": by_result["opp_accuracy"],
                    }
                ),
            ]
        )
        long["outcome"] = long["outcome"].str.title()
        st.plotly_chart(
            me_vs_opp_bars(long, "outcome", "acc", value_title="Game accuracy", height=300),
            width="stretch",
            theme=None,
        )

    st.subheader("One game, move by move")
    recent = games.sort_values("end_time", ascending=False).head(RECENT_GAMES)
    labels = {
        r["game_id"]: (
            f"{r['end_time']:%Y-%m-%d %H:%M} · {r['time_class']} · {r['my_outcome']} · "
            f"accuracy {r['my_accuracy']:.0f} vs {r['opp_accuracy']:.0f}"
        )
        for r in recent.to_dict("records")
    }
    game_id = st.selectbox(
        f"Game (your {RECENT_GAMES} most recent analysed)",
        list(labels),
        format_func=lambda g: labels[g],
    )
    if game_id is None:
        return
    header = query("explore.game_header", game_id)
    moves: pd.DataFrame = query("explore.game_moves", game_id)
    st.markdown(
        f"**You ({header['my_color']}, {header['my_pre_elo']:.0f}) vs "
        f"{header['opponent']} ({header['opp_pre_elo']:.0f})** · "
        f"{header['opening_name'] or 'Unknown opening'} · "
        f"[open in Game explorer]({explorer_url(game_id)}) · [Chess.com]({header['url']})"
    )
    st.plotly_chart(eval_chart(moves, header["my_color"]), width="stretch", theme=None)
    errors = moves[moves["classification"].isin(["mistake", "blunder"]) | moves["missed_mate"]]
    if len(errors):
        st.dataframe(
            pd.DataFrame(
                {
                    "Move": [
                        f"{n}{'.' if c == 'white' else '...'} {s}"
                        for n, c, s in zip(
                            errors["move_number"], errors["color"], errors["san"], strict=True
                        )
                    ],
                    "By": np.where(errors["is_mine"], "You", "Opponent"),
                    "Class": errors["classification"].str.title(),
                    "Win % lost": errors["win_loss"].round(0),
                    "Pattern": errors["primary_tag"],
                    "Engine line": errors["best_line"],
                }
            ),
            hide_index=True,
        )


def _quality_chart(df: pd.DataFrame) -> go.Figure:
    p = theme.palette()
    fig = go.Figure()
    rows = [name for _, name in WHO]
    for cls in theme.QUALITY_ORDER:
        shares = []
        counts = []
        for who, _ in WHO:
            hit = df[(df["who"] == who) & (df["classification"] == cls)]
            shares.append(float(hit["share"].iloc[0]) if len(hit) else 0.0)
            counts.append(int(hit["moves"].iloc[0]) if len(hit) else 0)
        fig.add_trace(
            go.Bar(
                y=rows,
                x=shares,
                name=cls.title(),
                orientation="h",
                marker={
                    "color": theme.quality_color(cls),
                    "line": {"color": p["surface"], "width": 2},
                },
                text=[f"{s:.0%}" if s >= 0.06 else "" for s in shares],
                textposition="inside",
                insidetextanchor="middle",
                customdata=counts,
                hovertemplate=(
                    f"%{{y}} · {cls}: %{{x:.1%}} (%{{customdata:,}} moves)<extra></extra>"
                ),
            )
        )
    theme.style(fig, height=200)
    fig.update_layout(barmode="stack", bargap=0.35, legend={"traceorder": "normal"})
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def _distribution_chart(games: pd.DataFrame) -> go.Figure:
    bins = np.arange(0, 102.5, 2.5)
    centres = (bins[:-1] + bins[1:]) / 2
    fig = go.Figure()
    for (who, name), column in zip(WHO, ("my_accuracy", "opp_accuracy"), strict=True):
        values = games[column].dropna().to_numpy()
        counts, _ = np.histogram(values, bins=bins)
        share = counts / max(len(values), 1)
        fig.add_trace(
            go.Scatter(
                x=centres,
                y=share,
                mode="lines",
                line={"color": theme.who_color(who), "width": 2, "shape": "hvh"},
                name=f"{name} (median {np.median(values):.0f})" if len(values) else name,
                hovertemplate=f"{name}: %{{y:.1%}} of games at %{{x:.0f}}<extra></extra>",
            )
        )
    theme.style(fig, height=300, x_title="Game accuracy", y_title="Share of games", y_percent=True)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(range=[0, 100])
    return fig
