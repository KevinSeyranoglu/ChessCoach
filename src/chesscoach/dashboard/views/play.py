"""Play page: training games against an engine that plays like your real opponents."""

from __future__ import annotations

import random
import uuid
from pathlib import Path
from typing import Any

import chess
import chess.svg
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from chesscoach.dashboard.common import get_config, require_analysis
from chesscoach.dashboard.theme import PALETTES
from chesscoach.db import connect
from chesscoach.engine.runner import EngineError
from chesscoach.patterns.tags import TAGS
from chesscoach.play.core import CLASSES, Style, load_style, opponent_book
from chesscoach.play.session import GameSession, PlaySettings
from chesscoach.stats import explore
from chesscoach.stats.filters import GameFilter

BOARD_SIZE = 520
_board = components.declare_component(
    "chessboard", path=str(Path(__file__).parents[1] / "components" / "chessboard")
)
PIECES = {s: chess.svg.piece(chess.Piece.from_symbol(s)) for s in "PNBRQKpnbrqk"}
ICONS = {
    "best": "✓", "excellent": "✓", "good": "·", "inaccuracy": "?!", "mistake": "?", "blunder": "??",
}  # fmt: skip
HINT_ARROW = "#1baf7a"
THREAT_ARROW = "#e34948"


def render(f: GameFilter) -> None:
    del f
    st.title("Play")
    st.caption(
        "Training games against Stockfish set to play like your real opponents at the "
        "rating you choose, with a blunder check, hints and a review. Offline only: never "
        "use an engine during games on Chess.com."
    )
    if not require_analysis():
        return
    game: GameSession | None = st.session_state.get("play")
    if game is None:
        _setup()
    else:
        _game(game)


# --- setup ----------------------------------------------------------------------------------


def _setup() -> None:
    cfg = get_config()
    mode = st.segmented_control(
        "Start from", ["New game", "A position I got wrong"], default="New game", key="play_mode"
    )
    left, right = st.columns(2, gap="large")
    with left:
        rating = st.select_slider(
            "Opponent plays like a player rated",
            options=list(range(500, 1301, 50)),
            value=1000,
            help="Move quality is copied from your real opponents around this rating, "
            "phase by phase (how often they find the best move, slip or blunder).",
        )
        blunder_check = st.toggle(
            "Blunder check",
            value=True,
            help="Before a mistake or blunder is played, you get a warning and can look again.",
        )
        limit = st.selectbox(
            "Think-time discipline",
            [None, 5, 8, 10, 15, 30],
            index=2,
            format_func=lambda v: "off" if v is None else f"warn after {v} s per move",
        )
    position: dict[str, Any] | None = None
    with right:
        if mode == "A position I got wrong":
            with connect(cfg.paths.db_path, read_only=True) as con:
                df = explore.training_positions(con, GameFilter(), None, None, 200)
            records = df.drop_duplicates("game_id").head(40).to_dict("records")
            if not records:
                st.info("No suitable positions yet.")
                return
            idx = st.selectbox(
                "Position",
                range(len(records)),
                format_func=lambda i: (
                    f"{records[i]['end_time']:%d %b} · {records[i]['time_class']} · move "
                    f"{records[i]['move_number']} · {records[i]['primary_tag'].replace('_', ' ')}"
                ),
            )
            chosen = {str(k): v for k, v in records[idx].items()}
            position = chosen
            st.image(
                chess.svg.board(
                    chess.Board(f"{chosen['epd']} 0 1"),
                    orientation=chess.WHITE if chosen["side_to_move"] == "white" else chess.BLACK,
                    size=260,
                ),
                width=260,
            )
            st.caption("You play the side to move: find a better move than in the game.")
            colour = str(chosen["side_to_move"])
        else:
            picked = st.segmented_control(
                "Your colour", ["White", "Black", "Random"], default="White", key="play_colour"
            )
            colour = (
                (picked or "White") if picked != "Random" else random.choice(["White", "Black"])
            )
            colour = colour.lower()
    if st.button("Start", type="primary"):
        with connect(cfg.paths.db_path, read_only=True) as con:
            style = load_style(con, rating)
        settings = PlaySettings(
            rating=rating,
            my_color=chess.WHITE if colour == "white" else chess.BLACK,
            blunder_check=blunder_check,
            think_limit_s=limit,
            start_fen=f"{position['epd']} 0 {position['move_number']}" if position else None,
            source_game=position["url"] if position else None,
        )
        db_path = cfg.paths.db_path

        def book(board: chess.Board) -> list[tuple[chess.Move, int]]:
            with connect(db_path, read_only=True) as con:
                return opponent_book(con, board)

        try:
            with st.spinner("Starting the engine…"):
                st.session_state["play"] = GameSession(cfg, settings, style, book=book)
        except (EngineError, OSError) as exc:
            st.error(f"Could not start Stockfish: {exc}")
            return
        st.session_state["play_id"] = uuid.uuid4().hex[:8]
        st.session_state["play_style"] = style
        for key in ("play_hint", "play_saved", "play_why"):
            st.session_state.pop(key, None)
        st.rerun()


# --- the game -------------------------------------------------------------------------------


def _game(game: GameSession) -> None:
    style: Style = st.session_state["play_style"]
    nonce = f"{st.session_state['play_id']}-{len(game.records)}-{game.pending is not None}"
    board_col, side = st.columns([6, 5], gap="large")

    with board_col:
        arrows: list[list[str]] = []
        hint = st.session_state.get("play_hint")
        if hint and hint[0] == len(game.records):
            arrows.append([hint[1][:2], hint[1][2:4], HINT_ARROW])
        pending = game.pending
        if pending is not None and pending.reply and st.session_state.get("play_why") == nonce:
            reply = pending.reply.uci()
            arrows.append([pending.move.uci()[:2], pending.move.uci()[2:4], "#898781"])
            arrows.append([reply[:2], reply[2:4], THREAT_ARROW])
        last = game.board.peek().uci() if game.board.move_stack else None
        interactive = game.my_turn and pending is None
        value = _board(
            fen=game.board.fen(),
            orientation="white" if game.settings.my_color == chess.WHITE else "black",
            legal=[m.uci() for m in game.board.legal_moves] if interactive else [],
            last_move=last,
            arrows=arrows,
            pieces=PIECES,
            interactive=interactive,
            nonce=nonce,
            size=BOARD_SIZE,
            start_fen=game.start_fen,
            history=_history(game),
            colors=_colors(),
            key="play_board",
            default=None,
        )
        if value and value.get("nonce") == nonce and st.session_state.get("play_done") != nonce:
            st.session_state["play_done"] = nonce
            with st.spinner("Thinking…"):
                game.try_move(value["uci"])
            st.rerun()

    with side:
        _status(game, style)
        if game.pending is not None:
            _warning(game, nonce)
        elif not game.over:
            _controls(game)
        _feedback(game)

    if game.over:
        _finished(game)


def _status(game: GameSession, style: Style) -> None:
    colour = "White" if game.settings.my_color == chess.WHITE else "Black"
    st.markdown(f"**You ({colour}) vs an engine playing like ~{game.settings.rating}**")
    source = (
        f"{style.moves:,} moves of your opponents rated {style.rating}±{style.window}"
        if style.moves
        else "a built-in profile"
    )
    st.caption(
        f"Opponent style from {source}; "
        f"{game.book_moves} of its moves so far were your real opponents' choices "
        "in the same position."
    )
    if game.over:
        score = game.my_score
        verdict = "You won" if score == 1 else "Draw" if score == 0.5 else "You lost"
        reason = "by resignation" if game.resigned else _ending(game.board)
        st.success(f"{verdict} {reason} ({game.result}).")
    elif game.my_turn:
        st.markdown("**Your move.**")


def _warning(game: GameSession, nonce: str) -> None:
    j = game.pending
    assert j is not None
    tag = j.tags[0] if j.tags else None
    st.warning(
        f"**{j.san} looks like {_article(j.classification)} {j.classification}**: it would drop "
        f"your winning chances from {j.win_before:.0f}% to {j.win_after:.0f}%."
        + (f"\n\nPattern: *{TAGS[tag]}*" if tag else "")
    )
    a, b, c = st.columns(3)
    if a.button("Look again", type="primary", width="stretch"):
        game.cancel_pending()
        st.rerun()
    if b.button("Why?", width="stretch"):
        st.session_state["play_why"] = nonce
        st.rerun()
    if c.button("Play it anyway", width="stretch"):
        with st.spinner("Thinking…"):
            game.try_move(j.move.uci(), confirm=True)
        st.rerun()
    if st.session_state.get("play_why") == nonce and j.reply_san:
        st.info(f"After {j.san}, the opponent's best answer is **{j.reply_san}** (red arrow).")


def _controls(game: GameSession) -> None:
    a, b, c = st.columns(3)
    if a.button("Hint", width="stretch", disabled=not game.my_turn):
        line = game.hint()
        if line is not None:
            st.session_state["play_hint"] = (len(game.records), line.move.uci())
            st.rerun()
    if b.button("Take back", width="stretch", disabled=len(game.records) < 2):
        game.take_back()
        st.rerun()
    if c.button("Resign", width="stretch"):
        game.resign()
        st.rerun()
    hint = st.session_state.get("play_hint")
    if hint and hint[0] == len(game.records):
        st.info(f"Hint: **{game.board.san(chess.Move.from_uci(hint[1]))}** (green arrow).")


def _feedback(game: GameSession) -> None:
    mine = [r for r in game.records if r.by == "me"]
    if not mine:
        return
    last = mine[-1]
    limit = game.settings.think_limit_s
    if limit and last.spent_s and last.spent_s > limit:
        st.info(f"⏱ {last.san} took {last.spent_s:.0f} s; your limit is {limit:.0f} s.")
    if last.classification in ("inaccuracy", "mistake", "blunder"):
        st.markdown(
            f"Your **{last.san}** was {_article(last.classification)} {last.classification} "
            f"(-{last.win_loss:.0f}% win chance). Better was **{last.best_san}**: "
            f"`{last.best_line}`"
        )
    elif last.classification in ("best", "excellent"):
        st.markdown(f"Your **{last.san}**: {last.classification}.")


def _history(game: GameSession) -> list[dict[str, Any]]:
    """Every move with the position after it, for stepping through the game on the board."""
    board = chess.Board(game.start_fen)
    out = []
    for r in game.records:
        board.push_uci(r.uci)
        out.append(
            {
                "san": r.san,
                "uci": r.uci,
                "fen": board.fen(),
                "icon": ICONS[r.classification] if r.by == "me" else "",
                "quality": CLASSES.index(r.classification) if r.by == "me" else None,
                "seconds": round(r.spent_s) if r.spent_s is not None else None,
            }
        )
    return out


def _colors() -> dict[str, dict[str, Any]]:
    """Both palettes: the board picks one from the page it sits on, so a theme switch
    (which does not rerun the script) recolours it too."""
    keys = ("ink", "muted", "grid", "quality", "me")
    return {mode: {k: p[k] for k in keys} for mode, p in PALETTES.items()}


def _finished(game: GameSession) -> None:
    s = game.summary()
    if st.session_state.get("play_saved") is None:
        st.session_state["play_saved"] = str(game.save())
    st.divider()
    st.subheader("Game review")
    cols = st.columns(4)
    cols[0].metric("Your accuracy", _num(s["my_accuracy"]))
    cols[1].metric("Engine accuracy", _num(s["engine_accuracy"]))
    cols[2].metric("Mistakes / blunders", f"{s['mistakes']} / {s['blunders']}")
    cols[3].metric("Avg. think time", f"{s['avg_think_s']:.1f} s" if s["avg_think_s"] else "–")
    if s["warnings_overridden"] or s["hints"]:
        st.caption(
            f"Blunder warnings ignored: {s['warnings_overridden']} · hints used: {s['hints']}"
        )
    if s["errors"]:
        st.dataframe(
            pd.DataFrame(
                {
                    "Move": [e["move"] for e in s["errors"]],
                    "Class": [e["class"] for e in s["errors"]],
                    "Win % lost": [e["win_loss"] for e in s["errors"]],
                    "Pattern": [", ".join(e["tags"]) for e in s["errors"]],
                    "Better": [e["best"] for e in s["errors"]],
                    "Engine line": [e["line"] for e in s["errors"]],
                }
            ),
            hide_index=True,
        )
    else:
        st.success("No mistakes or blunders. Well played.")
    st.caption(f"Saved to {st.session_state['play_saved']} and to your coaching history.")
    a, b = st.columns(2)
    a.download_button("Download PGN", game.pgn(), file_name="training-game.pgn")
    if b.button("New game", type="primary"):
        game.close()
        st.session_state.pop("play")
        st.rerun()


def _num(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "–"


def _ending(board: chess.Board) -> str:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return ""
    return {
        chess.Termination.CHECKMATE: "by checkmate",
        chess.Termination.STALEMATE: "by stalemate",
        chess.Termination.INSUFFICIENT_MATERIAL: "(insufficient material)",
        chess.Termination.THREEFOLD_REPETITION: "by repetition",
        chess.Termination.FIFTY_MOVES: "by the 50-move rule",
    }.get(outcome.termination, "")


def _article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"
