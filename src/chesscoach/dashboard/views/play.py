"""Play page: training games against an engine that plays like your real opponents."""

from __future__ import annotations

import dataclasses
import random
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess
import chess.svg
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from chesscoach.coach.agent import Coach, CoachError, make_client
from chesscoach.config import Config
from chesscoach.dashboard.common import get_config, require_analysis
from chesscoach.dashboard.theme import PALETTES
from chesscoach.db import connect
from chesscoach.engine.runner import EngineError
from chesscoach.patterns.tags import TAGS
from chesscoach.play.core import CLASSES, Style, load_style, opponent_book, own_ratings
from chesscoach.play.explain import Coaching, Explainer
from chesscoach.play.lichess import (
    available_bands,
    band_book,
    band_style,
    load_styles,
    styles_path,
)
from chesscoach.play.session import STOCKFISH_ELO, GameSession, PlaySettings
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
MAX_POSITIONS = 1000
OPPONENTS = {"My opponents": "mine", "Lichess players": "lichess", "Stockfish": "stockfish"}
HINT_ARROW = "#1baf7a"
THREAT_ARROW = "#e34948"


def render(f: GameFilter) -> None:
    st.title("Play")
    st.caption(
        "Training games against Stockfish set to play like your real opponents or like "
        "Lichess players at the rating you choose, or at its own strength limit; with a "
        "blunder check, hints and a review. Offline only: never use an engine during games "
        "on Chess.com."
    )
    if not require_analysis():
        return
    game: GameSession | None = st.session_state.get("play")
    if game is None:
        _setup(f)
    else:
        _game(game)


# --- setup ----------------------------------------------------------------------------------


def _setup(f: GameFilter) -> None:
    cfg = get_config()
    mode = st.segmented_control(
        "Start from", ["New game", "A position I got wrong"], default="New game", key="play_mode"
    )
    left, right = st.columns(2, gap="large")
    with left:
        picked_opponent = _opponent_picker(cfg)
        if picked_opponent is None:
            return
        opponent, rating = picked_opponent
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
            chosen = _position_picker(cfg, f)
            if chosen is None:
                return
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
        settings = PlaySettings(
            rating=rating,
            my_color=chess.WHITE if colour == "white" else chess.BLACK,
            blunder_check=blunder_check,
            think_limit_s=limit,
            start_fen=f"{position['epd']} 0 {position['move_number']}" if position else None,
            source_game=position["url"] if position else None,
            opponent=opponent,
        )
        book: Callable[[chess.Board], list[tuple[chess.Move, int]]] | None = None
        if opponent == "mine":
            with connect(cfg.paths.db_path, read_only=True) as con:
                style = load_style(con, rating)
            db_path = cfg.paths.db_path

            def own_book(board: chess.Board) -> list[tuple[chess.Move, int]]:
                with connect(db_path, read_only=True) as con:
                    return opponent_book(con, board)

            book = own_book
        elif opponent == "lichess":
            data = load_styles(styles_path(cfg))
            assert data is not None  # the picker only offers Lichess with data
            style, book = band_style(data, rating), band_book(data, rating)
        else:
            style = Style.fallback()  # unused: Stockfish picks the moves itself

        try:
            with st.spinner("Starting the engine…"):
                st.session_state["play"] = GameSession(
                    cfg, settings, style, book=book, explainer=Explainer.for_config(cfg)
                )
        except (EngineError, OSError) as exc:
            st.error(f"Could not start Stockfish: {exc}")
            return
        st.session_state["play_id"] = uuid.uuid4().hex[:8]
        st.session_state["play_style"] = style
        for key in ("play_hint", "play_saved", "play_why"):
            st.session_state.pop(key, None)
        st.rerun()


def _position_picker(cfg: Config, f: GameFilter) -> dict[str, Any] | None:
    """A position from the player's own mistakes, narrowed by the sidebar and two filters."""
    a, b = st.columns(2)
    tag = a.selectbox(
        "Mistake type",
        [None, *TAGS],
        format_func=lambda t: "Any" if t is None else t.replace("_", " ").capitalize(),
        help="The kind of error, as on the Mistakes page.",
    )
    phase = b.selectbox(
        "Phase",
        [None, "opening", "middlegame", "endgame"],
        format_func=lambda p: "Any" if p is None else p.capitalize(),
    )
    with connect(cfg.paths.db_path, read_only=True) as con:
        df = explore.training_positions(con, f, tag, phase, MAX_POSITIONS)
    if st.toggle("One position per game", value=False):
        df = df.drop_duplicates("game_id")
    records = [{str(k): v for k, v in r.items()} for r in df.to_dict("records")]
    if not records:
        st.info("No positions match. Widen the filters here or in the sidebar.")
        return None
    st.caption(
        f"{len(records):,} position{'s' if len(records) != 1 else ''} match"
        + (" (the most recent shown)" if len(records) == MAX_POSITIONS else "")
        + ", newest first. The sidebar filters (period, time control, colour, rating, "
        "opening) apply too."
    )
    key = "play_position_idx"
    if st.session_state.get(key, 0) >= len(records):
        st.session_state[key] = 0
    st.button(
        "🎲 Surprise me",
        on_click=lambda: st.session_state.update({key: random.randrange(len(records))}),
        help="A random position from the ones that match.",
    )
    idx = st.selectbox(
        "Position",
        range(len(records)),
        key=key,
        format_func=lambda i: (
            f"{records[i]['end_time']:%d %b %Y} · {records[i]['time_class']} · move "
            f"{records[i]['move_number']} · {records[i]['primary_tag'].replace('_', ' ')} · "
            f"lost {records[i]['win_loss']:.0f}%"
        ),
    )
    return records[idx]


def _opponent_picker(cfg: Config) -> tuple[str, int] | None:
    """Who the engine plays like, and at what rating; None if nothing can be offered."""
    kind = st.segmented_control(
        "Opponent",
        list(OPPONENTS),
        default="My opponents",
        key="play_opponent",
        help="**My opponents**: copies how your real Chess.com opponents at that rating "
        "play. **Lichess players**: the same, measured on Lichess games (Lichess "
        "ratings). **Stockfish**: the engine's own strength limit; not human-like.",
    )
    opponent = OPPONENTS[kind or "My opponents"]
    if opponent == "mine":
        with connect(cfg.paths.db_path, read_only=True) as con:
            ratings = own_ratings(con)
        if not ratings:
            st.caption(
                "Not enough analysed games yet to copy your opponents' style: "
                "the opponent uses a built-in profile of a ~1000 player."
            )
            return opponent, 1000
        rating = st.select_slider(
            "Plays like your opponents rated",
            options=ratings,
            value=min(ratings, key=lambda r: abs(r - 1000)),
            help="Move quality is copied from your real opponents within ±75 of this "
            "rating, phase by phase (how often they find the best move, slip or blunder). "
            "Only ratings you have played enough opponents at are offered.",
        )
    elif opponent == "lichess":
        bands = available_bands(load_styles(styles_path(cfg)))
        if not bands:
            st.info(
                "No Lichess data yet. Run `chesscoach lichess-styles` once: it samples "
                "Lichess games and analyses them (about half an hour)."
            )
            return None
        rating = st.select_slider(
            "Plays like Lichess players rated",
            options=bands,
            value=min(bands, key=lambda b: abs(b - 1500)),
            format_func=lambda b: f"{b}–{b + 99}",
            help="Measured on rated Lichess blitz and rapid games, the same way as your "
            "own games. Lichess ratings run higher than Chess.com's at club level.",
        )
    else:
        low, high = STOCKFISH_ELO
        rating = st.select_slider(
            "Stockfish strength (Elo)",
            options=[low, *range(1400, high, 100), high],
            value=1500,
            help="Stockfish's own UCI_Elo limit, calibrated against engines rather than "
            "Chess.com players. It weakens by sometimes choosing worse moves, so its "
            "mistakes do not look like a person's.",
        )
    return opponent, int(rating)


# --- the game -------------------------------------------------------------------------------


def _game(game: GameSession) -> None:
    style: Style = st.session_state["play_style"]
    nonce = _nonce(game)
    board_col, side = st.columns([6, 5], gap="large")

    with board_col:
        arrows: list[list[str]] = []
        hint = st.session_state.get("play_hint")
        if hint and hint[0] == len(game.records):
            arrows.append([hint[1][:2], hint[1][2:4], HINT_ARROW])
        pending = game.pending
        if pending is not None:
            # The held-back move stays visible, so the board does not look stuck.
            arrows.append([pending.move.uci()[:2], pending.move.uci()[2:4], "#898781"])
            if pending.reply and st.session_state.get("play_why") == nonce:
                reply = pending.reply.uci()
                arrows.append([reply[:2], reply[2:4], THREAT_ARROW])
        last = game.board.peek().uci() if game.board.move_stack else None
        interactive = game.my_turn and pending is None
        _board(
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
            on_change=_on_board_move,
        )

    with side:
        _status(game, style)
        if game.pending is not None:
            _warning(game, nonce)
        elif not game.over:
            _controls(game)
        _feedback(game)

    if game.over:
        _finished(game)


def _nonce(game: GameSession) -> str:
    """Identifies the board state the player is moving from; never repeats in a game."""
    return f"{st.session_state['play_id']}-{game.version}"


def _on_board_move() -> None:
    """Runs before the page is drawn, so a move shows in a single run of the script.

    A move made on an older board (its nonce no longer matches) is dropped; ``try_move``
    is still what bumps the version, so the board always gets fresh arguments and never
    waits for an answer that will not come.
    """
    game: GameSession | None = st.session_state.get("play")
    value = st.session_state.get("play_board")
    if game is None or not isinstance(value, dict):
        return
    if value.get("nonce") == _nonce(game):
        game.try_move(str(value.get("uci", "")))
    else:
        game.version += 1


def _status(game: GameSession, style: Style) -> None:
    colour = "White" if game.settings.my_color == chess.WHITE else "Black"
    st.markdown(f"**You ({colour}) vs {game.settings.opponent_label}**")
    if game.settings.opponent == "stockfish":
        st.caption("Stockfish's own strength limit: engine-like mistakes, not human ones.")
    elif game.settings.opponent == "lichess":
        st.caption(
            f"Opponent style from {style.moves:,} moves of Lichess players rated "
            f"{style.rating}–{style.rating + 99}; {game.book_moves} of its moves so far "
            "were their choices in the same position."
        )
    else:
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
    if st.session_state.get("play_why") == nonce:
        # What is wrong, without giving away the better move: the player gets to look again.
        reason = game.explainer.why_only(game.board, j) if game.explainer else ""
        arrow = " The red arrow shows the opponent's answer." if j.reply_san else ""
        st.info(f"{reason}{arrow}")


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
    if last.coaching is not None and last.coaching.praise:
        st.success(f"**{last.coaching.headline}** {last.coaching.why}")
    elif last.coaching is not None:
        with st.container(border=True):
            _coaching(last.coaching, key=f"live-{last.ply}")
            _ask_claude(game, last.ply)
    elif last.classification in ("best", "excellent"):
        st.markdown(f"Your **{last.san}**: {last.classification}.")


def _coaching(c: Coaching, key: str, *, books_open: bool = False) -> None:
    """The coach's notes on one move: no AI, all from the board, the engine and the books."""
    st.markdown(f"**{c.headline}**")
    st.markdown(c.why)
    if c.better:
        best, _, line = c.better.partition(" Engine line: ")
        st.markdown(f"{best}" + (f" Engine line: `{line}`" if line else ""))
    for p in c.principles:
        st.markdown(f"**Principle:** {p}")
    if c.habit:
        st.markdown(f"**Habit to build:** {c.habit}")
    if c.your_games:
        st.caption(c.your_games)
    if c.quotes:
        with st.expander("From the books", expanded=books_open, key=f"books-{key}"):
            for q in c.quotes:
                st.markdown(f"> {q.text}\n\n— *{q.cite}*")


def _ask_claude(game: GameSession, ply: int) -> None:
    """Optional: a longer explanation from the Claude coach, only with an API key."""
    if not _claude_available():
        return
    answers: dict[int, str] = st.session_state.setdefault("play_claude", {})
    if ply in answers:
        st.markdown(answers[ply])
        return
    if st.button("Ask the coach for more", key=f"claude-{ply}", help="Uses Claude (API key)."):
        question = _claude_question(game, ply)
        cfg = get_config()
        cfg = dataclasses.replace(cfg, coach=dataclasses.replace(cfg.coach, effort="medium"))
        with st.spinner("The coach is looking at the position…"):
            try:
                answers[ply] = Coach(cfg).ask(question, kind="play-move").text
            except CoachError as exc:
                answers[ply] = f"*The coach could not answer: {exc}*"
        st.rerun()


@st.cache_resource
def _claude_available() -> bool:
    try:
        make_client(get_config())
    except CoachError:
        return False
    return True


def _claude_question(game: GameSession, ply: int) -> str:
    record = game.records[ply - 1]
    board = chess.Board(game.start_fen)
    for r in game.records[: ply - 1]:
        board.push_uci(r.uci)
    c = record.coaching
    return (
        "I'm playing a training game and just made this move. Explain it like a coach "
        "sitting next to me: why it is bad, what I should have looked at before moving, "
        "and one habit to practise. Run analyze_position on the FEN before explaining any "
        "line that is not given here.\n\n"
        f"FEN before my move: {board.fen()}\n"
        f"My move: {record.san} ({record.classification}, -{record.win_loss:.0f}% win chance)\n"
        f"Engine's best move and line: {record.best_line}\n"
        f"Pattern tags: {', '.join(record.tags) or 'none'}\n"
        + (f"Board-based explanation so far: {c.as_text()}\n" if c else "")
    )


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
                    "Why": [e["why"] for e in s["errors"]],
                    "Better": [e["best"] for e in s["errors"]],
                    "Engine line": [e["line"] for e in s["errors"]],
                }
            ),
            hide_index=True,
        )
        st.markdown("**The coach's notes**")
        for e in s["errors"]:
            if e["coaching"] is not None:
                with st.expander(f"{e['move']} ({e['class']})", key=f"review-{e['ply']}"):
                    _coaching(e["coaching"], key=f"review-{e['ply']}", books_open=True)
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
