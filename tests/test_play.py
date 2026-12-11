"""Training games: the human-like opponent, move judging and the game session."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import chess
import pytest
from streamlit.testing.v1 import AppTest

from chesscoach.coach.memory import CoachMemory
from chesscoach.config import CONFIG_ENV, ClassificationConfig, Config
from chesscoach.dashboard.common import get_config
from chesscoach.db import connect
from chesscoach.engine.derive import derive_analysis
from chesscoach.engine.scores import Eval, win_percent
from chesscoach.play import core, lichess, session
from chesscoach.play.core import CLASSES, Line, Style, choose_move, judge, move_class
from chesscoach.play.explain import Explainer
from chesscoach.play.session import GameSession, PlaySettings
from tests.conftest import fake_evals, write_cache

T = ClassificationConfig()
STOCKFISH = shutil.which("stockfish") or (
    "/usr/games/stockfish" if Path("/usr/games/stockfish").exists() else None
)
needs_stockfish = pytest.mark.skipif(STOCKFISH is None, reason="Stockfish not installed")


def line(uci: str, cp: int | None = None, mate: int | None = None) -> Line:
    ev = Eval(cp=cp) if mate is None else Eval(mate=mate)
    return Line(chess.Move.from_uci(uci), ev, win_percent(ev), (chess.Move.from_uci(uci),))


# Losses vs the best move (win% points): 0, 0.9, 2.8, 5.5, 11.7, 31 -> one move per class.
LINES = [
    line("e2e4", 50), line("d2d4", 40), line("c2c4", 20), line("g1f3", -10),
    line("b1c3", -75), line("f2f3", -300),
]  # fmt: skip


def only(cls_: str) -> Style:
    shares = {p: {c: float(c == cls_) for c in CLASSES} for p in core.PHASES}
    return Style(1000, shares, 1, 75)


@pytest.mark.parametrize("cls_", CLASSES)
def test_choose_move_follows_the_drawn_class(cls_: str) -> None:
    move, got = choose_move(LINES, "middlegame", only(cls_), random.Random(1))
    assert got == cls_
    assert move == LINES[CLASSES.index(cls_)].move


def test_choose_move_when_the_style_never_plays_what_is_offered() -> None:
    # A blunder-only style in a position with no blunder on offer: best available.
    move, got = choose_move(LINES[:2], "endgame", only("blunder"), random.Random(1))
    assert got == "best" and move == LINES[0].move


def test_calibration_matches_the_target_given_availability() -> None:
    target = dict(zip(CLASSES, [0.37, 0.19, 0.15, 0.12, 0.09, 0.08], strict=True))
    sets = (
        [frozenset(CLASSES)] * 40
        + [frozenset({"best", "blunder"})] * 30
        + [frozenset({"best", "excellent", "mistake"})] * 30
    )
    weights = core.calibrate(target, sets)
    produced = dict.fromkeys(CLASSES, 0.0)
    for available in sets:
        total = sum(weights[c] for c in available)
        for c in available:
            produced[c] += weights[c] / total / len(sets)
    for c in CLASSES:
        assert produced[c] == pytest.approx(target[c], abs=0.005)


def test_shipped_availability_file() -> None:
    sets = core.availability()
    assert set(sets) == set(core.PHASES)
    assert all(len(v) >= 100 and all("best" in s for s in v) for v in sets.values())
    assert Style.fallback().weights is not None


def test_choose_move_matches_the_style_distribution() -> None:
    # Uncalibrated (weights=None): with every class on offer, picks follow the shares.
    style = Style(1000, Style.fallback().shares, 1, 75)
    rng = random.Random(7)
    picks = [choose_move(LINES, "middlegame", style, rng)[1] for _ in range(4000)]
    for cls_, target in style.shares["middlegame"].items():
        assert picks.count(cls_) / len(picks) == pytest.approx(target, abs=0.025)


def test_move_class_boundaries() -> None:
    assert move_class(0.0, False, T) == "best"
    assert move_class(2.0, False, T) == "excellent"
    assert move_class(5.0, False, T) == "good"
    assert move_class(10.0, False, T) == "inaccuracy"
    assert move_class(20.0, False, T) == "mistake"
    assert move_class(20.1, False, T) == "blunder"
    assert move_class(30.0, True, T) == "best"


def test_judge_names_the_blunder() -> None:
    # 2...Qh4?? hangs the queen to Nxh4.
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2")
    before = [line("b8c6", 30), line("d7d6", 20)]
    after = line("f3h4", 900)  # White's best reply after the blunder
    j = judge(board, chess.Move.from_uci("d8h4"), before, after)
    assert j.classification == "blunder" and j.is_error
    assert j.best_san == "Nc6" and j.reply_san == "Nxh4"
    assert j.tags[0] == "hung_piece"


def test_judge_best_move() -> None:
    board = chess.Board()
    j = judge(board, chess.Move.from_uci("e2e4"), [line("e2e4", 30)], line("e7e5", -30))
    assert j.classification == "best" and not j.tags


# --- data -------------------------------------------------------------------------------------


@pytest.fixture
def analysed(ingested: Config) -> Config:
    write_cache(ingested, fake_evals(ingested))
    derive_analysis(ingested)
    return ingested


def test_style_falls_back_without_enough_data(analysed: Config) -> None:
    with connect(analysed.paths.db_path, read_only=True) as con:
        style = core.load_style(con, 1250)
    assert style.moves == 0 and style.shares == Style.fallback().shares


def test_style_from_data(analysed: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "MIN_STYLE_MOVES", 1)
    with connect(analysed.paths.db_path, read_only=True) as con:
        style = core.load_style(con, 1250)
    assert style.moves > 0 and style.window == 75
    for phase in style.shares.values():
        assert sum(phase.values()) in (0, pytest.approx(1.0))


def test_opponent_book(analysed: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board()
    board.push_san("e4")
    with connect(analysed.paths.db_path, read_only=True) as con:
        assert core.opponent_book(con, board) == []  # seen twice: below BOOK_MIN_GAMES
        monkeypatch.setattr(core, "BOOK_MIN_GAMES", 1)
        book = {m.uci(): n for m, n in core.opponent_book(con, board)}
    assert book == {"e7e5": 1, "f7f5": 1}  # g1 and g3 start 1.e4; g2 is 1.d4


# --- the session with a real engine --------------------------------------------------------


@pytest.fixture
def fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session, "NODES", 20_000)


@needs_stockfish
def test_game_flow(analysed: Config, fast: None) -> None:
    game = GameSession(analysed, PlaySettings(seed=1), Style.fallback())
    try:
        assert game.my_turn and game.records == []
        assert game.try_move("e2e5") is None  # illegal
        j = game.try_move("e2e4")
        assert j is not None and len(game.records) == 2  # my move and the reply
        assert game.records[0].by == "me" and game.records[1].by == "engine"
        assert game.hint() is not None and game.hints == 1
        assert game.take_back() and len(game.records) == 0 and game.my_turn
        game.try_move("d2d4")
        game.resign()
        assert game.over and game.result == "0-1" and game.my_score == 0.0
        s = game.summary()
        assert s["moves"] == 1 and s["result"] == "0-1"
        assert game.pgn().startswith('[Event "ChessCoach training game"]')
        path = game.save()
        assert path.exists() and path.parent.name == "play"
        sessions = CoachMemory(analysed.paths.coach_db_path).recent_sessions()
        assert sessions[0]["kind"] == "play"
    finally:
        game.close()


@needs_stockfish
def test_blunder_check_holds_the_move(analysed: Config, fast: None) -> None:
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    settings = PlaySettings(my_color=chess.BLACK, start_fen=fen, seed=2)
    game = GameSession(analysed, settings, Style.fallback())
    try:
        j = game.try_move("d8h4")  # hangs the queen
        assert j is not None and j.is_error and game.pending is not None
        assert game.records == [] and game.my_turn  # nothing played yet
        game.cancel_pending()
        game.try_move("d8h4", confirm=True)
        assert game.records[0].san == "Qh4" and game.records[0].classification == "blunder"
    finally:
        game.close()


@needs_stockfish
def test_engine_moves_first_as_white_and_uses_the_book(analysed: Config, fast: None) -> None:
    def book(board: chess.Board) -> list[tuple[chess.Move, int]]:
        return [(chess.Move.from_uci("g2g3"), 5)] if board.ply() == 0 else []

    game = GameSession(
        analysed, PlaySettings(my_color=chess.BLACK, seed=3), Style.fallback(), book=book
    )
    try:
        assert game.records[0].san == "g3" and game.book_moves == 1 and game.my_turn
    finally:
        game.close()


# --- page ------------------------------------------------------------------------------------


def test_play_page_setup_renders(analysed: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    assert analysed.source is not None
    monkeypatch.setenv(CONFIG_ENV, str(analysed.source))
    at = AppTest.from_string(
        "from chesscoach.dashboard.views import play\n"
        "from chesscoach.stats.filters import GameFilter\n"
        "play.render(GameFilter())\n",
        default_timeout=30,
    )
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value == "Play"
    assert any(b.label == "Start" for b in at.button)


def test_play_page_opponent_choices(analysed: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    assert analysed.source is not None
    monkeypatch.setenv(CONFIG_ENV, str(analysed.source))
    get_config.clear()  # cached per process: an earlier page test left its own config
    script = (
        "from chesscoach.dashboard.views import play\n"
        "from chesscoach.stats.filters import GameFilter\n"
        "play.render(GameFilter())\n"
    )

    def page(opponent: str) -> AppTest:
        at = AppTest.from_string(script, default_timeout=30)
        at.session_state["play_opponent"] = opponent
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        return at

    at = page("Stockfish")
    assert at.select_slider[0].label == "Stockfish strength (Elo)"
    assert any(b.label == "Start" for b in at.button)

    at = page("Lichess players")  # no data yet: explains how to get it
    assert "chesscoach lichess-styles" in at.info[0].value
    assert not any(b.label == "Start" for b in at.button)

    data = {"bands": {"1600": {"moves": 9_999, "sides": 1, "counts": {}, "book": {}}}}
    path = lichess.styles_path(analysed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    at = page("Lichess players")
    assert at.select_slider[0].label == "Plays like Lichess players rated"
    assert at.select_slider[0].options == ["1600–1699"]


def test_own_ratings(analysed: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    with connect(analysed.paths.db_path, read_only=True) as con:
        assert core.own_ratings(con) == []  # three games: far too few moves
        monkeypatch.setattr(core, "MIN_STYLE_MOVES", 1)
        elos = {r[0] for r in con.execute("SELECT opp_pre_elo FROM game_facts").fetchall()}
        ratings = core.own_ratings(con)
    assert ratings
    assert all(any(abs(r - e) <= core.OWN_WINDOW for e in elos) for r in ratings)


@needs_stockfish
def test_stockfish_opponent(analysed: Config, fast: None) -> None:
    def book(board: chess.Board) -> list[tuple[chess.Move, int]]:
        return [(chess.Move.from_uci("g2g3"), 5)]

    settings = PlaySettings(my_color=chess.BLACK, seed=4, opponent="stockfish", rating=1320)
    assert settings.opponent_label == "Stockfish limited to 1320 Elo"
    game = GameSession(analysed, settings, Style.fallback(), book=book)
    try:
        assert game.limited is not None and len(game.records) == 1 and game.my_turn
        assert game.book_moves == 0  # Stockfish ignores the human book
        assert game.records[0].classification in CLASSES
        assert "Stockfish limited to 1320 Elo" in game.pgn()
    finally:
        game.close()


@needs_stockfish
def test_session_coaches_the_players_mistakes(analysed: Config, fast: None) -> None:
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    settings = PlaySettings(my_color=chess.BLACK, start_fen=fen, seed=5)
    game = GameSession(analysed, settings, Style.fallback(), explainer=Explainer())
    try:
        game.try_move("d8h4", confirm=True)  # hangs the queen
        coaching = game.records[0].coaching
        assert coaching is not None and "queen on h4" in coaching.why
        assert game.summary()["errors"][0]["why"] == coaching.why
        assert "queen on h4" in game.pgn()
    finally:
        game.close()


@needs_stockfish
def test_board_states_never_repeat(analysed: Config, fast: None) -> None:
    """Regression: "Look again" and take-back used to recreate an earlier board key, so
    the next move was taken for one already handled and the board froze."""
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    game = GameSession(analysed, PlaySettings(my_color=chess.BLACK, start_fen=fen, seed=6),
                       Style.fallback())  # fmt: skip
    seen = [game.version]
    try:
        game.try_move("d8h4")  # held back by the blunder check
        assert game.pending is not None
        seen.append(game.version)
        game.cancel_pending()  # "Look again"
        seen.append(game.version)
        game.try_move("b8c6")  # a normal move and the engine's reply
        seen.append(game.version)
        assert game.take_back()
        seen.append(game.version)
        assert game.try_move("e1e8") is None  # illegal: still a new state
        seen.append(game.version)
        game.resign()
        seen.append(game.version)
    finally:
        game.close()
    assert seen == sorted(set(seen)), seen


def test_board_move_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    import streamlit

    from chesscoach.dashboard.views import play as page

    class FakeGame:
        def __init__(self) -> None:
            self.version = 3
            self.played: list[str] = []

        def try_move(self, uci: str) -> None:
            self.played.append(uci)
            self.version += 1

    game = FakeGame()
    state: dict[str, object] = {"play": game, "play_id": "g", "play_board": None}
    monkeypatch.setattr(streamlit, "session_state", state)
    page._on_board_move()  # nothing sent yet
    state["play_board"] = {"uci": "e2e4", "nonce": "g-3"}
    page._on_board_move()
    assert game.played == ["e2e4"] and game.version == 4
    page._on_board_move()  # the same value again: stale, ignored, but the board refreshes
    assert game.played == ["e2e4"] and game.version == 5


def test_play_page_position_picker(analysed: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    assert analysed.source is not None
    monkeypatch.setenv(CONFIG_ENV, str(analysed.source))
    get_config.clear()
    at = AppTest.from_string(
        "from chesscoach.dashboard.views import play\n"
        "from chesscoach.stats.filters import GameFilter\n"
        "play.render(GameFilter())\n",
        default_timeout=30,
    )
    at.session_state["play_mode"] = "A position I got wrong"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [s.label for s in at.selectbox]
    assert "Mistake type" in labels and "Phase" in labels
    # The three test games yield either some positions or a clear "none match" note.
    assert "Position" in labels or any("No positions match" in i.value for i in at.info)
