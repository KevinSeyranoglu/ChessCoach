"""Chart and board pieces shared by several pages."""

from __future__ import annotations

from typing import Any

import chess
import chess.svg
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chesscoach.dashboard import theme

WHO = (("me", "You"), ("opponent", "Opponents"))


def explorer_link_config(label: str = "Open") -> Any:
    return st.column_config.LinkColumn(
        label, display_text=label, help="Open in the Game explorer (new tab)"
    )


def explorer_url(game_id: str) -> str:
    return f"explorer?game={game_id}"


def me_vs_opp_bars(
    df: pd.DataFrame,
    category: str,
    value: str,
    *,
    value_title: str,
    percent: bool = False,
    labels: dict[str, str] | None = None,
    height: int = 320,
    fmt: str = ".1f",
) -> go.Figure:
    """Grouped bars: one category axis, me vs opponents side by side."""
    p = theme.palette()
    fig = go.Figure()
    value_fmt = ".1%" if percent else fmt
    for who, name in WHO:
        sub = df[df["who"] == who]
        cats = [labels.get(c, c) if labels else c for c in sub[category]]
        fig.add_trace(
            go.Bar(
                x=cats,
                y=sub[value],
                name=name,
                marker={"color": theme.who_color(who), "line": {"color": p["surface"], "width": 2}},
                hovertemplate=f"{name} · %{{x}}: %{{y:{value_fmt}}}<extra></extra>",
            )
        )
    theme.style(fig, height=height, y_title=value_title, y_percent=percent)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.05, barcornerradius=4)
    return fig


def eval_chart(moves: pd.DataFrame, my_color: str, current_ply: int | None = None) -> go.Figure:
    """My winning chances after every move, errors marked in their quality colour."""
    p = theme.palette()
    df = moves[moves["white_win"].notna()].copy()
    df["my_win"] = df["white_win"] if my_color == "white" else 100 - df["white_win"]
    df["label"] = [
        f"{n}{'.' if c == 'white' else '...'} {s}"
        for n, c, s in zip(df["move_number"], df["color"], df["san"], strict=True)
    ]
    fig = go.Figure()
    fig.add_hline(y=50, line={"color": p["baseline"], "width": 1})
    fig.add_trace(
        go.Scatter(
            x=df["ply"],
            y=df["my_win"],
            mode="lines",
            name="Your winning chances",
            line={"color": p["me"], "width": 2},
            fill="tozeroy",
            fillcolor=p["band"],
            customdata=df[["label", "classification"]].to_numpy(),
            hovertemplate="%{customdata[0]} (%{customdata[1]})<br>You: %{y:.0f}%<extra></extra>",
        )
    )
    for cls in ("inaccuracy", "mistake", "blunder"):
        for mine, symbol, who in ((True, "circle", "you"), (False, "diamond", "opponent")):
            sub = df[(df["classification"] == cls) & (df["is_mine"] == mine)]
            if not len(sub):
                continue
            fig.add_trace(
                go.Scatter(
                    x=sub["ply"],
                    y=sub["my_win"],
                    mode="markers",
                    name=f"{cls.title()} ({who})",
                    marker={
                        "color": theme.quality_color(cls),
                        "size": 10 if cls != "inaccuracy" else 8,
                        "symbol": symbol,
                        "line": {"color": p["surface"], "width": 2},
                    },
                    customdata=sub[["label", "win_loss"]].to_numpy(),
                    hovertemplate=(
                        f"%{{customdata[0]}}: {cls} by {who}<br>"
                        "cost %{customdata[1]:.0f} points of win%<extra></extra>"
                    ),
                )
            )
    if current_ply is not None:
        fig.add_vline(x=current_ply, line={"color": p["ink_secondary"], "width": 1, "dash": "dot"})
    theme.style(fig, height=300, y_title="Your win %", x_title="Half-move")
    fig.update_yaxes(range=[0, 100], ticksuffix="%")
    fig.update_layout(hovermode="closest")
    return fig


def board_svg(
    epd: str,
    *,
    flipped: bool,
    last_move: str | None = None,
    best_move: str | None = None,
    size: int = 420,
) -> str:
    board, _ = chess.Board.from_epd(epd)
    arrows = []
    if best_move:
        move = chess.Move.from_uci(best_move)
        arrows.append((move.from_square, move.to_square))
    last = chess.Move.from_uci(last_move) if last_move else None
    return chess.svg.board(
        board,
        lastmove=last,
        arrows=arrows,
        orientation=chess.BLACK if flipped else chess.WHITE,
        size=size,
    )
