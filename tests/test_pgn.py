from __future__ import annotations

from datetime import datetime

import chess
import pytest

from chesscoach.pgn.parse import (
    ParseError,
    game_phase,
    material_balance,
    opening_from_eco_url,
    parse_game,
    parse_time_control,
)
from tests.factories import OPPONENT, USER, make_raw_game


def test_basic_game_from_white_perspective() -> None:
    raw = make_raw_game(
        "g1",
        moves="e4 e5 Nf3 Nc6",
        clocks=[179.0, 178.5, 177.0, 170.0],
        start=datetime(2025, 1, 10, 12, 0, 0),
        duration_s=300,
        accuracies={"white": 91.5, "black": 80.25},
    )
    parsed = parse_game(raw, USER, "2025-01")
    g = parsed.game

    assert (g.my_color, g.my_outcome, g.my_score, g.end_reason) == ("white", "win", 1.0, "resigned")
    assert (g.my_elo, g.opp_elo, g.opponent) == (1200, 1250, OPPONENT)
    assert (g.my_accuracy, g.opp_accuracy) == (91.5, 80.25)
    assert g.start_time == datetime(2025, 1, 10, 12, 0, 0)
    assert g.duration_s == 300
    assert (g.base_s, g.inc_s, g.ply_count, g.is_standard) == (180, 0, 4, True)
    assert g.result == "1-0"
    assert g.pgn == raw["pgn"]

    assert [m.san for m in parsed.moves] == ["e4", "e5", "Nf3", "Nc6"]
    assert [m.uci for m in parsed.moves] == ["e2e4", "e7e5", "g1f3", "b8c6"]
    assert [m.is_mine for m in parsed.moves] == [True, False, True, False]
    assert [m.time_spent_s for m in parsed.moves] == pytest.approx([1.0, 1.5, 2.0, 8.5])
    assert parsed.moves[0].position_after == parsed.moves[1].position_before
    assert len(parsed.positions) == 5  # start + one per ply


def test_increment_counts_towards_time_spent() -> None:
    raw = make_raw_game("g1", time_control="120+1", clocks=[119.5, 120.0, 115.0, 118.0])
    moves = parse_game(raw, USER, "2025-01").moves
    # white: 120 + 1 - 119.5 = 1.5, then 119.5 + 1 - 115 = 5.5
    assert [m.time_spent_s for m in moves] == pytest.approx([1.5, 1.0, 5.5, 3.0])


def test_black_perspective_loss() -> None:
    raw = make_raw_game(
        "g1", white=OPPONENT, black=USER.upper(), white_result="win", black_result="checkmated"
    )
    g = parse_game(raw, USER, "2025-01").game
    assert (g.my_color, g.my_outcome, g.my_score, g.end_reason) == (
        "black",
        "loss",
        0.0,
        "checkmated",
    )
    assert (g.my_elo, g.opp_elo) == (1250, 1200)
    assert g.result == "1-0"  # White (the opponent) won


def test_draw() -> None:
    raw = make_raw_game("g1", white_result="repetition", black_result="repetition")
    g = parse_game(raw, USER, "2025-01").game
    assert (g.my_outcome, g.my_score, g.end_reason, g.result) == (
        "draw",
        0.5,
        "repetition",
        "1/2-1/2",
    )


def test_aborted_game_is_not_a_loss() -> None:
    raw = make_raw_game("g1", moves="", white_result="aborted", black_result="aborted")
    g = parse_game(raw, USER, "2025-01").game
    assert (g.my_outcome, g.my_score, g.ply_count) == ("aborted", None, 0)


def test_daily_game_has_no_clock_data() -> None:
    raw = make_raw_game(
        "g1", time_control="1/86400", time_class="daily", clocks=[86000, 80000, 50000, 4000]
    )
    parsed = parse_game(raw, USER, "2025-01")
    assert (parsed.game.base_s, parsed.game.inc_s) == (None, None)
    assert all(m.clock_s is None and m.time_spent_s is None for m in parsed.moves)


def test_chess960_is_flagged_non_standard() -> None:
    fen = "rkbbqrnn/pppppppp/8/8/8/8/PPPPPPPP/RKBBQRNN w FAfa - 0 1"
    raw = make_raw_game("g1", moves="e4 e5", rules="chess960", fen=fen)
    parsed = parse_game(raw, USER, "2025-01")
    assert parsed.game.is_standard is False
    assert parsed.game.initial_fen == fen
    assert [m.san for m in parsed.moves] == ["e4", "e5"]


def test_move_flags() -> None:
    raw = make_raw_game("g1", moves="e4 f5 exf5 g5 Qh5#")
    moves = parse_game(raw, USER, "2025-01").moves
    assert moves[2].is_capture and moves[2].piece == "P"
    assert moves[4].is_check and moves[4].piece == "Q"

    castle = make_raw_game("g2", moves="e4 e5 Nf3 Nc6 Bc4 Bc5 O-O")
    assert parse_game(castle, USER, "2025-01").moves[6].is_castle

    promo = make_raw_game("g3", moves="a8=Q+", fen="8/P7/8/8/8/8/8/k6K w - - 0 1")
    move = parse_game(promo, USER, "2025-01").moves[0]
    assert (move.promotion, move.is_check, move.material_balance) == ("q", True, 9)


def test_transpositions_share_a_position_key() -> None:
    a = parse_game(make_raw_game("a", moves="Nf3 Nf6 g3 g6"), USER, "2025-01")
    b = parse_game(make_raw_game("b", moves="g3 g6 Nf3 Nf6"), USER, "2025-01")
    assert a.moves[-1].position_after == b.moves[-1].position_after


@pytest.mark.parametrize(
    ("raw_kwargs", "message"),
    [
        ({"white": "someone", "black": "else"}, "not a player"),
        ({"white_result": "mystery", "black_result": "win"}, "unknown result code"),
        ({"moves": "e4 e4"}, "PGN error"),
    ],
)
def test_invalid_games_raise(raw_kwargs: dict[str, str], message: str) -> None:
    with pytest.raises(ParseError, match=message):
        parse_game(make_raw_game("g1", **raw_kwargs), USER, "2025-01")  # type: ignore[arg-type]


def test_missing_field_raises() -> None:
    raw = make_raw_game("g1")
    del raw["end_time"]
    with pytest.raises(ParseError, match="missing"):
        parse_game(raw, USER, "2025-01")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://www.chess.com/openings/Closed-Sicilian-Defense-Grand-Prix-Attack-3...g6-4.Bc4",
            ("Closed Sicilian Defense Grand Prix Attack", "Closed Sicilian Defense"),
        ),
        (
            "https://www.chess.com/openings/Queens-Pawn-Opening-Accelerated-London-System",
            ("Queens Pawn Opening Accelerated London System", "Queens Pawn Opening"),
        ),
        ("https://www.chess.com/openings/Undefined", (None, None)),
        (None, (None, None)),
    ],
)
def test_opening_from_eco_url(url: str | None, expected: tuple[str | None, str | None]) -> None:
    assert opening_from_eco_url(url) == expected


def test_parse_time_control() -> None:
    assert parse_time_control("180") == (180, 0)
    assert parse_time_control("120+1") == (120, 1)
    assert parse_time_control("1/86400") == (None, None)
    with pytest.raises(ParseError):
        parse_time_control("fast")


def test_game_phase_and_material() -> None:
    start = chess.Board()
    assert game_phase(start, 1) == "opening"
    assert game_phase(start, 30) == "middlegame"
    assert game_phase(chess.Board("4k3/pppp4/8/8/8/8/PPPP4/4K3 w - - 0 1"), 5) == "endgame"
    assert material_balance(start) == 0
    assert material_balance(chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")) == 9
