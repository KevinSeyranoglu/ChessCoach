"""Lichess opponent styles: sampling, measuring and using them."""

from __future__ import annotations

import io
from collections import Counter
from datetime import date
from typing import Any

import chess
import chess.pgn
import chess.polyglot
import pytest
import responses

from chesscoach.config import Config
from chesscoach.db import run
from chesscoach.engine.cache import open_cache, register_settings, settings_id
from chesscoach.play import lichess
from chesscoach.play.core import CLASSES, PHASES

# 24 plies of a normal opening, enough to pass MIN_PLIES.
MOVES = [
    "e4",
    "e5",
    "Nf3",
    "Nc6",
    "Bb5",
    "a6",
    "Ba4",
    "Nf6",
    "O-O",
    "Be7",
    "Re1",
    "b5",
    "Bb3",
    "d6",
    "c3",
    "O-O",
    "h3",
    "Nb8",
    "d4",
    "Nbd7",
    "Nbd2",
    "Bb7",
    "Bc2",
    "Re8",
]


def pgn(
    white_elo: str = "1510",
    black_elo: str = "1720",
    event: str = "Rated Blitz game",
    termination: str = "Normal",
    plies: int = len(MOVES),
    white_title: str | None = None,
) -> str:
    game = chess.pgn.Game()
    game.headers.update(
        {"Event": event, "WhiteElo": white_elo, "BlackElo": black_elo, "Termination": termination}
    )
    if white_title:
        game.headers["WhiteTitle"] = white_title
    node: chess.pgn.GameNode = game
    board = chess.Board()
    for san in MOVES[:plies]:
        move = board.parse_san(san)
        board.push(move)
        node = node.add_variation(move)
    return str(game)


def stream(*games: str) -> io.StringIO:
    return io.StringIO("\n\n".join(games) + "\n")


def headers(text: str) -> chess.pgn.Headers:
    h = chess.pgn.read_headers(io.StringIO(text))
    assert h is not None
    return h


def test_wanted_sides() -> None:
    both = [(chess.WHITE, 1500), (chess.BLACK, 1700)]
    assert lichess.wanted_sides(headers(pgn()), Counter(), 10) == both
    assert lichess.wanted_sides(headers(pgn()), Counter({1500: 10}), 10) == both[1:]
    for bad in (
        pgn(event="Casual Blitz game"),
        pgn(event="Rated Bullet game"),
        pgn(termination="Abandoned"),
        pgn(white_title="BOT"),
        pgn(white_elo="?", black_elo="900"),  # unrated, and 900 is below every band
    ):
        assert lichess.wanted_sides(headers(bad), Counter(), 10) == []
    rapid = headers(pgn(event="Rated Rapid tournament https://lichess.org/tournament/x"))
    assert len(lichess.wanted_sides(rapid, Counter(), 10)) == 2


def test_sample_games_filters_and_drops_the_last_game() -> None:
    sample = lichess.sample_games(
        stream(
            pgn(),  # both players
            pgn(event="Casual Blitz game"),
            pgn(white_title="BOT"),
            pgn(plies=12),  # too short
            pgn(white_elo="2050", black_elo="1999"),
            pgn(white_elo="1300", black_elo="1300"),  # last: may be cut off, so unused
        ),
        per_band=10,
    )
    assert sample.games_scanned == 6
    assert sorted((s.band, s.color) for s in sample.sides) == [
        (1500, chess.WHITE),
        (1700, chess.BLACK),
        (1900, chess.BLACK),
        (2000, chess.WHITE),
    ]
    assert len(sample.pgns) == 2
    white = next(s for s in sample.sides if s.band == 1500)
    assert len(white.moves) == len(MOVES) // 2
    assert [m.ply for m in white.moves[:3]] == [1, 3, 5]
    assert {m.phase for m in white.moves} <= set(PHASES)
    first = white.moves[0]
    assert first.key_before == chess.polyglot.zobrist_hash(chess.Board())
    assert sample.positions[first.key_before] == chess.Board().epd()


def test_sample_games_stops_when_bands_are_full(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lichess, "BANDS", (1500, 1700))
    sample = lichess.sample_games(stream(*[pgn()] * 5), per_band=2)
    assert sample.games_scanned == 3  # the second game is used once the third is read
    assert Counter(s.band for s in sample.sides) == {1500: 2, 1700: 2}


def _cache_evals(cfg: Config, sample: lichess.Sample, blunder_key: int) -> str:
    """Every position 0.00 with an unplayed best move, except one after-position that
    is +8 for the side to move there (so the move into it was a blunder)."""
    sid = settings_id("Synthetic", cfg.engine.nodes, cfg.engine.multipv)
    with open_cache(cfg.paths.engine_cache_path) as cache:
        register_settings(cache, sid, "Synthetic", cfg.engine.nodes, cfg.engine.multipv)
        for key in sample.positions:
            run(
                cache,
                "INSERT INTO evals VALUES (?, ?, 1, 'a1a2', ?, NULL, 1, 1, 1, '', '')",
                [key, sid, 800 if key == blunder_key else 0],
            )
    return sid


def _built(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(lichess, "BOOK_MIN_GAMES", 1)
    sample = lichess.sample_games(stream(pgn(), pgn(), pgn()), per_band=10)  # 2 used
    white = next(s for s in sample.sides if s.band == 1500)
    sid = _cache_evals(cfg, sample, white.moves[3].key_after)
    return {"bands": lichess.classify_sample(cfg, sample, sid)}


def test_classify_sample(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    bands = _built(cfg, monkeypatch)["bands"]
    assert set(bands) == {"1500", "1700"}
    white = bands["1500"]
    assert white["sides"] == 2 and white["moves"] == len(MOVES)  # 12 moves x 2 games
    counts = Counter({c: sum(white["counts"][p][c] for p in PHASES) for c in CLASSES})
    assert counts["blunder"] == 2 and counts["excellent"] == len(MOVES) - 2
    start = f"{chess.polyglot.zobrist_hash(chess.Board()):016x}"
    assert white["book"][start] == {"e2e4": 2}
    assert start not in bands["1700"]["book"]  # Black never moves from the start


def test_band_style_book_and_availability(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _built(cfg, monkeypatch)
    assert lichess.available_bands(data) == []  # far below MIN_STYLE_MOVES
    monkeypatch.setattr(lichess, "MIN_STYLE_MOVES", 1)
    assert lichess.available_bands(data) == [1500, 1700]
    assert lichess.available_bands(None) == []
    style = lichess.band_style(data, 1500)
    assert style.rating == 1500 and style.moves == len(MOVES) and style.weights is not None
    for phase in style.shares.values():
        assert sum(phase.values()) in (0, pytest.approx(1.0))
    book = lichess.band_book(data, 1500)
    assert book(chess.Board()) == [(chess.Move.from_uci("e2e4"), 2)]
    after = chess.Board()
    after.push_san("d4")
    assert book(after) == []


def test_default_month() -> None:
    assert lichess.default_month(date(2026, 12, 11)) == "2026-10"
    assert lichess.default_month(date(2026, 1, 15)) == "2025-11"


@responses.activate
def test_download_prefix_keeps_only_the_start(cfg: Config) -> None:
    url = lichess.SOURCE_URL.format(month="2026-10")
    responses.get(url, body=b"x" * 3_000_000)
    dest = cfg.paths.data_dir / "lichess" / "f.pgn.zst"
    assert lichess.download_prefix(cfg, url, dest, 1_000_000).stat().st_size == 1_000_000
    assert lichess.download_prefix(cfg, url, dest, 1_000_000) == dest  # kept: no new request
    assert len(responses.calls) == 1

    missing = lichess.SOURCE_URL.format(month="2099-01")
    responses.get(missing, status=404)
    with pytest.raises(lichess.LichessError, match="earlier --month"):
        lichess.download_prefix(cfg, missing, dest.with_name("g.pgn.zst"), 10)
