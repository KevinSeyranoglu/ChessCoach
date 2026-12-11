from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from chesscoach.config import Config
from chesscoach.db import connect, run
from chesscoach.engine.derive import derive_analysis
from chesscoach.engine.scores import game_accuracy
from chesscoach.patterns import build
from chesscoach.patterns import tags as tags_module
from chesscoach.patterns.tags import TAGS, MoveContext, tag_move
from chesscoach.stats import profile
from chesscoach.stats.filters import GameFilter
from tests.conftest import fake_evals, write_cache

# --- Lichess game accuracy ----------------------------------------------------


def test_game_accuracy_perfect_game() -> None:
    assert game_accuracy([0] * 40, 0) == (100.0, 100.0)


def test_game_accuracy_edge_cases() -> None:
    assert game_accuracy([], 15) == (None, None)
    assert game_accuracy([30], 15) == (100.0, None)  # Black has not moved


def test_game_accuracy_single_blunder_by_hand() -> None:
    # 40 plies at 0.00; White's 11th move (ply 21) drops to -10: 50% -> 2.45% win.
    # Move accuracy 10.85. Window = 40 // 10 = 4; the three moves whose window spans
    # the drop get weight 12 (std clamped), all others 0.5.
    #   weighted = (18*0.5*100 + 12*100 + 12*10.85) / (18*0.5 + 24) = 67.58
    #   harmonic = 20 / (19/100 + 1/10.85)                           = 70.87
    #   accuracy = (67.58 + 70.87) / 2                                = 69.23
    white, black = game_accuracy([0] * 20 + [-1000] * 20, 0)
    assert white == pytest.approx(69.23, abs=0.01)
    assert black == 100.0


def test_game_accuracy_smaller_blunder_costs_less() -> None:
    white, black = game_accuracy([0] * 20 + [-300] * 20, 0)
    assert white == pytest.approx(83.32, abs=0.01)
    assert black == 100.0


def test_game_accuracy_is_colour_symmetric() -> None:
    # Black blunders instead (ply 22): mirror image of the White case.
    white, black = game_accuracy([0] * 21 + [1000] * 19, 0)
    assert white == 100.0
    assert black is not None and black < 75


# --- mistake tags on real positions (hand-checked) --------------------------------


def ctx(epd: str, played: str, best: str | None, reply: str | None, **kw: Any) -> MoveContext:
    fields: dict[str, Any] = {
        "mate_before": None,
        "mate_after": None,
        "missed_mate": False,
        "best_margin": None,
    }
    fields.update(kw)
    return MoveContext(epd, played, best, reply, **fields)


def test_hung_piece() -> None:
    # 1. b3?? takes the b2-pawn's protection away from the c3-knight: ...Qxc3.
    epd = "4rrk1/pp1n1pp1/2p1pq1p/3p4/8/2NB3P/PPP1QPP1/R4RK1 w - -"
    assert tag_move(ctx(epd, "b2b3", "f2f4", "f6c3")) == ["hung_piece"]


def test_equal_trade_is_not_a_hung_piece() -> None:
    # ...Bxc4 wins a bishop but blocks the queen's defence of b4; Qxb4 only wins it back.
    epd = "r3r1k1/ppp2p1p/4b2p/2N5/1nB2q2/1Q3N2/PP3PPP/R4RK1 b - -"
    assert "hung_piece" not in tag_move(ctx(epd, "e6c4", "f4c4", "b3b4"))


def test_losing_exchange() -> None:
    # ...Bxa4 (bishop for a pawn), bxa4.
    epd = "r3k2r/pppb1ppp/3p4/q2np3/Pn2N3/1P2P3/2PPNPPP/1KRQ1B1R b kq -"
    assert tag_move(ctx(epd, "d7a4", "b7b5", "b3a4")) == ["losing_exchange"]


def test_allowed_fork() -> None:
    # ...Bxd7? instead of ...Nxd7; Be7 hits the f8-rook and the undefended c5-knight.
    # Not missed_material: ...Bxd7 took the rook too, just with the wrong piece.
    epd = "2k2r2/pppR1p1p/2p1b3/2n3B1/6P1/2N2P2/PPP4P/5RK1 b - -"
    assert tag_move(ctx(epd, "e6d7", "c5d7", "g5e7")) == ["allowed_fork"]


def test_missed_material() -> None:
    # 1. e3? misses Bxc7, winning the undefended queen.
    epd = "rnb1kbnr/ppqppppp/2p5/8/3P1B2/8/PPP1PPPP/RN1QKBNR w KQkq -"
    assert tag_move(ctx(epd, "e2e3", "f4c7", "d7d6")) == ["missed_material"]


def test_capturing_the_same_material_is_not_missed_material() -> None:
    # ...Rxg5 also takes the queen, just not with the best piece.
    epd = "r1bq2r1/ppp2p1k/7p/3pp1Q1/3nP1PN/2NP1P2/PPP1B3/2KR2R1 b - -"
    assert "missed_material" not in tag_move(ctx(epd, "g8g5", "d8g5", "e4d5"))


def test_missed_tactic_needs_an_only_move() -> None:
    # ...Nxe5? instead of ...Qh4+.
    epd = "r1bqkbnr/pppp1ppp/2n5/4P3/4P3/8/PPPP2PP/RNBQKBNR b KQkq -"
    assert tag_move(ctx(epd, "c6e5", "d8h4", "b1c3", best_margin=30.0)) == ["missed_tactic"]
    assert tag_move(ctx(epd, "c6e5", "d8h4", "b1c3", best_margin=5.0)) == ["tactical_other"]


def test_quiet_mistake() -> None:
    epd = "r2qkb1r/ppp1pppp/2n2n2/8/3PpB2/4PN2/PPP2PPP/RN1QK2R w KQkq -"
    assert tag_move(ctx(epd, "f3g5", "f3e5", "h7h6")) == ["quiet_mistake"]


def test_mate_tags_and_priority() -> None:
    epd = "r2qkb1r/ppp1pppp/2n2n2/8/3PpB2/4PN2/PPP2PPP/RN1QK2R w KQkq -"
    tags = tag_move(ctx(epd, "f3g5", "f3e5", "h7h6", missed_mate=True, mate_after=-3))
    assert tags == ["missed_mate", "allowed_mate"]
    # already being mated: allowing mate is not a new error
    tags = tag_move(ctx(epd, "f3g5", "f3e5", "h7h6", mate_before=-4, mate_after=-3))
    assert "allowed_mate" not in tags


def test_illegal_engine_moves_are_ignored() -> None:
    epd = "r2qkb1r/ppp1pppp/2n2n2/8/3PpB2/4PN2/PPP2PPP/RN1QK2R w KQkq -"
    assert tag_move(ctx(epd, "f3g5", "a1a8", "a8a1")) == ["quiet_mistake"]


def test_tag_order_is_the_priority_order() -> None:
    assert list(TAGS)[:2] == ["missed_mate", "allowed_mate"]
    assert list(TAGS)[-1] == "quiet_mistake"


# --- tables built after derivation -------------------------------------------------


def test_patterns_are_built_with_the_analysis(ingested: Config) -> None:
    write_cache(ingested, fake_evals(ingested))
    report = derive_analysis(ingested)
    assert report is not None
    with connect(ingested.paths.db_path, read_only=True) as con:
        assert run(con, "SELECT count(*) FROM game_accuracy") == [(3,)]
        candidates = run(
            con,
            """
            SELECT count(*) FROM move_analysis
            WHERE classification IN ('inaccuracy', 'mistake', 'blunder') OR missed_mate
            """,
        )[0][0]
        assert report.tagged_moves == candidates > 0
        # every candidate has exactly one primary tag, all tags are known
        assert run(con, "SELECT count(*) FROM move_tags WHERE tag_rank = 1") == [(candidates,)]
        tags = {r[0] for r in run(con, "SELECT DISTINCT tag FROM move_tags")}
        assert tags <= set(TAGS)
        # clock before a move: base time for each side's first move
        first = run(
            con, "SELECT clock_before_s FROM move_facts WHERE ply <= 2 ORDER BY game_id, ply"
        )
        assert {r[0] for r in first} == {180}


def test_tagging_is_incremental(ingested: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    write_cache(ingested, fake_evals(ingested))
    derive_analysis(ingested)
    calls: list[int] = []
    real = tags_module.tag_rows

    def counting(rows: Any) -> Any:
        rows = list(rows)
        calls.append(len(rows))
        return real(rows)

    monkeypatch.setattr(build, "tag_rows", counting)
    derive_analysis(ingested)
    assert calls == []  # nothing new to tag


def test_profile_queries(ingested: Config) -> None:
    write_cache(ingested, fake_evals(ingested))
    derive_analysis(ingested)
    f = GameFilter()
    with connect(ingested.paths.db_path, read_only=True) as con:
        total_moves = run(con, "SELECT count(*) FROM move_analysis")[0][0]

        summary = profile.accuracy_summary(con, f)
        assert summary.iloc[-1]["time_class"] == "all"
        assert summary.iloc[-1]["games"] == 3

        phases = profile.errors_by_phase(con, f)
        assert phases["moves"].sum() == total_moves
        assert set(phases["who"]) == {"me", "opponent"}

        assert profile.errors_by_clock(con, f)["moves"].sum() <= total_moves
        profile.errors_by_think_time(con, f)

        conv = profile.conversion(con, f)
        assert (conv["games"] <= 3).all()

        weak = profile.weaknesses(con, f)
        assert set(weak["tag"]) <= set(TAGS)
        assert weak["decided_losses"].sum() == 0  # every test game is a win for me

        assert len(profile.accuracy_trend(con, f, min_games=1)) == 1
        assert profile.opening_outcomes(con, f, min_games=1).empty  # all games < 20 plies


def test_dashboard_queries(ingested: Config) -> None:
    write_cache(ingested, fake_evals(ingested))
    derive_analysis(ingested)
    f = GameFilter()
    with connect(ingested.paths.db_path, read_only=True) as con:
        quality = profile.quality_distribution(con, f)
        for who in ("me", "opponent"):
            assert quality[quality["who"] == who]["share"].sum() == pytest.approx(1.0)

        by_game = profile.accuracy_by_game(con, f)
        assert len(by_game) == 3 and by_game["end_time"].is_monotonic_increasing

        assert len(profile.opening_lines(con, f, "Kings Pawn Opening", 1)) >= 1
        assert profile.time_trouble(con, f).empty  # the test games carry no clocks
        assert profile.clock_curve(con, f).empty  # fewer than 30 games per move
        assert profile.opponent_bands(con, f).empty  # under 10 games per band
        assert profile.frequent_opponents(con, f, 1)["games"].tolist() == [3]

        comp = profile.recent_vs_previous(con, f, 1)
        assert comp["period"].tolist() == ["recent", "previous"]
        assert comp["games"].tolist() == [1, 1]


def test_explore_queries(ingested: Config) -> None:
    from chesscoach.stats import explore

    write_cache(ingested, fake_evals(ingested))
    derive_analysis(ingested)
    f = GameFilter()
    with connect(ingested.paths.db_path, read_only=True) as con:
        games = explore.game_list(con, f)
        assert games["game_id"].tolist() == ["g3", "g2", "g1"]  # newest first
        assert explore.game_list(con, f, search="nobody").empty
        assert explore.game_list(con, f, outcomes=("loss",)).empty

        header = explore.game_header(con, "g3")
        assert header is not None
        ours = run(con, "SELECT my_accuracy FROM game_accuracy WHERE game_id = 'g3'")[0][0]
        # Our accuracy, not Chess.com's same-named column (None for these games).
        assert header["my_accuracy"] == pytest.approx(ours)
        assert pd.isna(header["chesscom_my_accuracy"])
        assert explore.game_header(con, "missing") is None

        moves = explore.game_moves(con, "g3")
        assert moves["ply"].tolist() == [1, 2, 3, 4, 5]
        assert moves["white_win"].between(0, 100).all()
        assert moves.iloc[0]["epd_before"].startswith("rnbqkbnr/pppppppp")

        for tag in TAGS:
            explore.tag_examples(con, f, tag)
