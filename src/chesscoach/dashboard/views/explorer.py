"""Game explorer: search games, replay one on a board with the engine's view."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from chesscoach.dashboard.common import describe, query
from chesscoach.dashboard.views.components import board_svg, eval_chart
from chesscoach.patterns.tags import TAGS
from chesscoach.stats.explore import OUTCOMES
from chesscoach.stats.filters import GameFilter

LIMIT = 500


def render(f: GameFilter) -> None:
    st.title("Game explorer")
    st.caption(describe(f))

    params = st.query_params
    left, mid, right = st.columns([3, 2, 1])
    search = left.text_input(
        "Search opponent or opening", value=params.get("q", ""), key="explorer_q"
    )
    outcomes = mid.multiselect(
        "Result", list(OUTCOMES), default=list(OUTCOMES), format_func=str.title
    )
    analysed_only = right.toggle("Analysed only", value=False)
    games: pd.DataFrame = query(
        "explore.game_list", f, search.strip(), tuple(outcomes), analysed_only, LIMIT
    )
    if not len(games):
        st.info("No games match.")
        return
    st.caption(
        f"{len(games):,} games{' (most recent ' + str(LIMIT) + ')' if len(games) == LIMIT else ''}"
        " · select a row to open it"
    )
    table = pd.DataFrame(
        {
            "Date": games["end_time"].dt.strftime("%Y-%m-%d %H:%M"),
            "Time": games["time_control"],
            "As": games["my_color"].str.title(),
            "Opponent": games["opponent"],
            "Ratings": [
                f"{_int(a)} vs {_int(b)}"
                for a, b in zip(games["my_pre_elo"], games["opp_pre_elo"], strict=True)
            ],
            "Result": games["my_outcome"].str.title(),
            "How": games["end_reason"],
            "Opening": games["opening_name"],
            "Moves": games["move_count"],
            "Your acc.": games["my_accuracy"].round(0),
            "Opp. acc.": games["opp_accuracy"].round(0),
            "Your blunders": games["my_blunders"],
        }
    )
    picked = st.dataframe(
        table,
        hide_index=True,
        height=300,
        on_select="rerun",
        selection_mode="single-row",
        key="explorer_table",
    )
    rows = picked.selection.rows if picked else []
    if rows:
        game_id = str(games.iloc[rows[0]]["game_id"])
    elif params.get("game"):
        game_id = str(params["game"])
    else:
        game_id = str(games.iloc[0]["game_id"])
    _game(game_id)


def _game(game_id: str) -> None:
    header = query("explore.game_header", game_id)
    if header is None:
        st.warning("That game is not in the database.")
        return
    moves: pd.DataFrame = query("explore.game_moves", game_id)
    if not len(moves):
        st.info("This game has no moves.")
        return

    st.divider()
    acc = (
        f" · accuracy {header['my_accuracy']:.0f} vs {header['opp_accuracy']:.0f}"
        if pd.notna(header.get("my_accuracy"))
        else " · not analysed yet"
    )
    st.subheader(
        f"You ({header['my_color']}) vs {header['opponent']} — {header['my_outcome']} "
        f"by {header['end_reason']}"
    )
    st.caption(
        f"{header['end_time']:%Y-%m-%d %H:%M} · {header['time_class']} {header['time_control']} · "
        f"{header['opening_name'] or 'Unknown opening'}{acc} · [Chess.com]({header['url']})"
    )

    if st.session_state.get("explorer_game") != game_id:
        st.session_state["explorer_game"] = game_id
        st.session_state["explorer_ply"] = len(moves)
    n = len(moves)

    board_col, info_col = st.columns([5, 6], gap="large")
    with board_col:
        nav = st.columns(4)
        nav[0].button("⏮", on_click=_set_ply, args=(0,), width="stretch", help="Start")
        nav[1].button(
            "◀",
            on_click=_step,
            args=(-1, n),
            width="stretch",
            help="Previous move",
        )
        nav[2].button("▶", on_click=_step, args=(1, n), width="stretch", help="Next move")
        nav[3].button("⏭", on_click=_set_ply, args=(n,), width="stretch", help="End")
        ply = st.slider("Half-move", 0, n, key="explorer_ply")
        show_best = st.toggle("Show engine's best move here", value=False)

        if ply == 0:
            epd, last = moves.iloc[0]["epd_before"], None
        else:
            row = moves.iloc[ply - 1]
            epd, last = row["epd_after"], row["uci"]
        best = None
        if show_best and ply < n and isinstance(moves.iloc[ply]["best_move"], str):
            best = moves.iloc[ply]["best_move"]
        st.image(
            board_svg(epd, flipped=header["my_color"] == "black", last_move=last, best_move=best),
            width=420,
        )
    with info_col:
        if moves["white_win"].notna().any():
            st.plotly_chart(
                eval_chart(moves, header["my_color"], current_ply=ply or None),
                width="stretch",
                theme=None,
            )
        else:
            st.info("Run `chesscoach analyze` to see the engine's evaluation of this game.")
        if ply > 0:
            _move_card(moves.iloc[ply - 1])

    with st.expander("All moves"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Ply": moves["ply"],
                    "Move": [
                        f"{m}{'.' if c == 'white' else '...'} {s}"
                        for m, c, s in zip(
                            moves["move_number"], moves["color"], moves["san"], strict=True
                        )
                    ],
                    "Class": moves["classification"],
                    "Win % lost": moves["win_loss"].round(0),
                    "Clock (s)": moves["clock_s"].round(1),
                    "Time spent (s)": moves["time_spent_s"].round(1),
                    "Pattern": moves["primary_tag"],
                    "Engine line": moves["best_line"],
                }
            ),
            hide_index=True,
        )


def _move_card(row: pd.Series) -> None:
    who = "You" if row["is_mine"] else "Opponent"
    label = f"{row['move_number']}{'.' if row['color'] == 'white' else '...'} {row['san']}"
    if not isinstance(row["classification"], str):
        st.markdown(f"**{label}** ({who})")
        return
    st.markdown(
        f"**{label}** ({who}) — **{row['classification']}**, "
        f"win chances {row['win_before']:.0f}% → {row['win_after']:.0f}% for the mover"
    )
    if row["classification"] != "best" and isinstance(row["best_line"], str):
        st.markdown(f"Engine preferred: `{row['best_line']}`")
    tags = row["tags"]
    if isinstance(tags, (list, tuple, np.ndarray)):
        for tag in tags:
            st.markdown(f"- *{tag}*: {TAGS.get(tag, '')}")
    if isinstance(row["time_spent_s"], float) and pd.notna(row["time_spent_s"]):
        st.caption(f"Time spent {row['time_spent_s']:.1f}s · clock {row['clock_s']:.1f}s")


def _set_ply(ply: int) -> None:
    st.session_state["explorer_ply"] = ply


def _step(delta: int, n: int) -> None:
    current = int(st.session_state.get("explorer_ply", 0))
    st.session_state["explorer_ply"] = max(0, min(n, current + delta))


def _int(value: object) -> str:
    return "?" if value is None or pd.isna(value) else str(int(value))  # type: ignore[call-overload]
