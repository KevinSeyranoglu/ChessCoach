from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import pytest

from chesscoach.config import Config, load_config
from chesscoach.db import connect
from chesscoach.db.ingest import ingest
from chesscoach.stats import queries
from chesscoach.stats.filters import GameFilter
from chesscoach.stats.metrics import diff_bucket_label, expected_score, wilson_interval
from tests.factories import OPPONENT, USER, make_raw_game, write_month


def test_expected_score() -> None:
    assert expected_score(1500, 1500) == pytest.approx(0.5)
    assert expected_score(1600, 1200) == pytest.approx(0.9091, abs=1e-4)
    assert expected_score(1200, 1600) == pytest.approx(1 - 0.9091, abs=1e-4)


def test_wilson_interval() -> None:
    low, high = wilson_interval(0.5, 100)
    assert low == pytest.approx(0.4038, abs=1e-4)
    assert high == pytest.approx(0.5962, abs=1e-4)
    assert wilson_interval(1.0, 10)[1] == pytest.approx(1.0)
    assert all(math.isnan(x) for x in wilson_interval(0.5, 0))


def test_diff_bucket_labels() -> None:
    assert diff_bucket_label(-50) == "< -40"
    assert diff_bucket_label(-10) == "-10 to +0"
    assert diff_bucket_label(0) == "+0 to +10"
    assert diff_bucket_label(40) == "≥ +40"


def game(uuid: str, day: int, **kw: Any) -> dict[str, Any]:
    return make_raw_game(uuid, start=datetime(2025, 1, day, 12), **kw)


@pytest.fixture
def con(tmp_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    path = tmp_path / "config.toml"
    path.write_text(f'[chesscom]\nusername = "{USER}"\n', encoding="utf-8")
    cfg: Config = load_config(path, env={})
    c960 = "rkbbqrnn/pppppppp/8/8/8/8/PPPPPPPP/RKBBQRNN w FAfa - 0 1"
    games = [
        # rated blitz sequence; ratings are post-game, as on Chess.com
        game("b1", 1, white_rating=1200, black_rating=1300),  # win, first game: no delta
        game("b2", 2, white_rating=1208, black_rating=1250),  # win (+8)
        game(  # loss (-8) as black
            "b3",
            3,
            white=OPPONENT,
            black=USER,
            white_rating=1400,
            black_rating=1200,
            white_result="win",
            black_result="resigned",
            clocks=[178, 175, 170, 160],
        ),
        game(  # rapid draw
            "r1",
            4,
            time_class="rapid",
            time_control="600",
            white_rating=900,
            black_rating=950,
            white_result="agreed",
            black_result="agreed",
        ),
        game("u1", 5, rated=False, white_rating=1180, black_rating=1600),  # unrated win
        game("x1", 6, white_result="aborted", black_result="aborted"),  # excluded
        game("c960", 7, rules="chess960", moves="e4", fen=c960),  # excluded
    ]
    write_month(cfg.paths.raw_dir, 2025, 1, games)
    ingest(cfg, workers=1)
    with connect(cfg.paths.db_path, read_only=True) as connection:
        yield connection


def test_pre_game_ratings_are_reconstructed(con: duckdb.DuckDBPyConnection) -> None:
    rows = con.execute(
        """
        SELECT game_id, rating_change, my_pre_elo, opp_pre_elo, rating_diff
        FROM game_facts WHERE game_id IN ('b1', 'b2', 'b3', 'u1') ORDER BY end_time
        """
    ).fetchall()
    assert rows == [
        ("b1", None, 1200, 1300, 100),  # no previous game: post-game values
        ("b2", 8, 1200, 1258, 58),  # +8 for me, assumed -8 for the opponent
        ("b3", -8, 1208, 1392, 184),  # as black: my_elo is black's rating
        ("u1", None, 1180, 1600, 420),  # unrated: rating did not move
    ]


def test_summary_excludes_aborted_and_variants(con: duckdb.DuckDBPyConnection) -> None:
    s = queries.summary(con, GameFilter())
    assert (s["games"], s["wins"], s["draws"], s["losses"]) == (5, 3, 1, 1)
    assert s["score"] == pytest.approx(3.5 / 5)
    assert s["ci_low"] < s["score"] < s["ci_high"]
    assert s["over_expected"] == pytest.approx(s["score"] - s["expected"])


@pytest.mark.parametrize(
    ("flt", "expected_games"),
    [
        (GameFilter(time_classes=("rapid",)), 1),
        (GameFilter(color="black"), 1),
        (GameFilter(rated_only=True), 4),
        (GameFilter(start=date(2025, 1, 2), end=date(2025, 1, 3)), 2),
        (GameFilter(opp_elo_min=1300, opp_elo_max=1400), 2),
        (GameFilter(opening_family="Kings Pawn Opening"), 5),
        (GameFilter(opening_family="Sicilian Defense"), 0),
    ],
)
def test_filters(con: duckdb.DuckDBPyConnection, flt: GameFilter, expected_games: int) -> None:
    assert queries.summary(con, flt)["games"] == expected_games


def test_results_by_rating_diff_buckets_are_clamped(con: duckdb.DuckDBPyConnection) -> None:
    df = queries.results_by(con, GameFilter(), "rating_diff")
    # diffs 58, 50, 100, 184, 420 all clamp into the top bucket (>= +40)
    assert dict(zip(df["key"], df["games"], strict=True)) == {40: 5}
    assert (df["ci_low"] <= df["score"]).all()
    assert (df["score"] <= df["ci_high"]).all()


def test_results_by_min_games(con: duckdb.DuckDBPyConnection) -> None:
    df = queries.results_by(con, GameFilter(), "time_class", min_games=2)
    assert list(df["key"]) == ["blitz"]


def test_rating_history_and_current(con: duckdb.DuckDBPyConnection) -> None:
    history = queries.rating_history(con, GameFilter())
    assert list(history[history.time_class == "blitz"]["rating"]) == [1200, 1208, 1200]
    current = queries.current_ratings(con, GameFilter()).set_index("time_class")
    assert current.loc["blitz", "rating"] == 1200
    assert current.loc["blitz", "start_rating"] == 1200


def test_time_by_phase_uses_my_moves_only(con: duckdb.DuckDBPyConnection) -> None:
    df = queries.time_by_phase(con, GameFilter(time_classes=("blitz",)))
    # b3: I am black; my clocks 175 -> 160 with base 180 => 5 s then 15 s
    assert df["moves"].sum() == 2
    assert df["avg_seconds"].iloc[0] == pytest.approx(10.0)


def test_filter_options(con: duckdb.DuckDBPyConnection) -> None:
    opts = queries.filter_options(con)
    assert opts["first_day"] == date(2025, 1, 1)
    assert opts["time_classes"][0] == "blitz"
    assert opts["opening_families"] == ["Kings Pawn Opening"]
