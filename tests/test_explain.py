"""The coach at the board: explanations read off the position, with no AI."""

from __future__ import annotations

from pathlib import Path

import chess
import pytest

from chesscoach.config import Config, load_config
from chesscoach.engine.derive import derive_analysis
from chesscoach.knowledge.index import KnowledgeBase, kb_path
from chesscoach.play import explain
from chesscoach.play.core import Judgement
from chesscoach.play.explain import BOOKS, BookQuote, Explainer, principles, why
from tests.conftest import fake_evals, write_cache


def judged(
    fen: str,
    san: str,
    *,
    best: str,
    reply: str | None = None,
    cls: str = "blunder",
    tags: tuple[str, ...] = (),
    best_line: str = "",
    reply_line: str = "",
    margin: float | None = None,
) -> tuple[chess.Board, Judgement]:
    board = chess.Board(fen)
    move = board.parse_san(san)
    after = board.copy()
    after.push(move)
    return board, Judgement(
        move=move,
        san=san,
        classification=cls,
        win_before=50.0,
        win_after=10.0,
        win_loss=40.0,
        best_move=board.parse_san(best),
        best_san=best,
        best_line_san=best_line or best,
        reply=after.parse_san(reply) if reply else None,
        reply_san=reply,
        tags=list(tags),
        reply_line_san=reply_line,
        best_margin=margin,
    )


AFTER_E4_E5_NF3 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
QUEEN_ON_D5 = "4k3/8/8/3q4/8/2N5/8/4K3 w - - 0 1"


def test_hung_piece_moved_into_capture() -> None:
    board, j = judged(AFTER_E4_E5_NF3, "Qh4", best="Nc6", reply="Nxh4", tags=("hung_piece",))
    assert why(board, j, "hung_piece") == (
        "Qh4 puts your queen on h4 where Nxh4 wins it, and nothing defends it."
    )


def test_hung_piece_defender_moved_away() -> None:
    fen = "k2q4/8/8/8/3N4/8/8/3Q2K1 w - - 0 1"
    board, j = judged(fen, "Qh5", best="Nf3", reply="Qxd4", tags=("hung_piece",))
    assert why(board, j, "hung_piece") == (
        "Qh5 takes away the only defender of your knight on d4: Qxd4 wins it."
    )


def test_allowed_fork_names_both_targets() -> None:
    fen = "4k3/8/8/8/1n6/8/7P/R3K3 w - - 0 1"
    board, j = judged(fen, "h3", best="Ra4", reply="Nc2+", tags=("allowed_fork",))
    assert why(board, j, "allowed_fork") == (
        "Nc2+ attacks your rook on a1 and king on e1 at once: you can save only one."
    )


def test_missed_material_and_losing_exchange() -> None:
    board, j = judged(QUEEN_ON_D5, "Kf2", best="Nxd5", tags=("missed_material",))
    assert why(board, j, "missed_material") == "Nxd5 would have won the queen on d5 for free."

    fen = "4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1"
    board, j = judged(fen, "Qxd5", best="Kd2", reply="exd5", tags=("losing_exchange",))
    assert why(board, j, "losing_exchange") == (
        "You took a pawn with your queen, but the trade costs you more than you won: "
        "exd5 recaptures."
    )


def test_mates_quiet_and_fallback_sentences() -> None:
    fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    board, j = judged(fen, "Nf3", best="Qxf7#", best_line="4. Qxf7#", tags=("missed_mate",))
    assert why(board, j, "missed_mate") == "You had a forced mate: 4. Qxf7#."
    board, j = judged(
        AFTER_E4_E5_NF3, "g5", best="Nc6", reply="Nxe5", reply_line="3. Nxe5 d6 4. Nf3"
    )
    assert why(board, j, "allowed_mate") == "g5 allows a forced mate: 3. Nxe5 d6 4. Nf3."
    assert why(board, j, "quiet_mistake") == (
        "Nothing tactical went wrong: g5 just does less for your position than Nc6."
    )
    assert why(board, j, "tactical_other").startswith("The tactics after g5 favour your opponent")


def test_principles() -> None:
    board = chess.Board()
    board.push_san("e4")
    board.push_san("e5")
    assert principles(board, board.parse_san("Qh5")) == ["early_queen"]
    start = chess.Board()
    assert principles(start, start.parse_san("g4")) == ["flank_pawn"]
    assert principles(start, start.parse_san("Na3")) == ["rim_knight"]
    assert principles(start, start.parse_san("Nf3")) == []
    late = chess.Board("r1bqk2r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 0 12")
    assert "king_in_centre" in principles(late, late.parse_san("h3"))
    castled = chess.Board("r1bq1rk1/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQ1RK1 w - - 0 8")
    assert principles(castled, castled.parse_san("g4")) == ["castled_pawns"]


def test_explain_a_blunder_with_stats_and_books(monkeypatch: pytest.MonkeyPatch) -> None:
    quotes = {text: BookQuote(text, "A Book (1921)") for texts in BOOKS.values() for text in texts}
    monkeypatch.setattr(explain, "_verified", lambda path, text: quotes[text])

    class FakeKb:
        path = Path("kb.sqlite")

    stats = {
        "hung_piece": {
            "per_100_games": 49.8, "vs_opponents": 1.17, "rank": 2, "decided_losses": 1255,
        }
    }  # fmt: skip
    ex = Explainer(stats, FakeKb())  # type: ignore[arg-type]
    board, j = judged(
        AFTER_E4_E5_NF3, "Qh4", best="Nc6", reply="Nxh4", tags=("hung_piece",),
        best_line="2... Nc6 3. d4",
    )  # fmt: skip
    c = ex.explain(board, j)
    assert c is not None and not c.praise
    assert c.headline == "Qh4 is a blunder: your winning chances drop from 50% to 10%."
    assert c.better == "Better was Nc6. Engine line: 2... Nc6 3. d4"
    assert c.habit == explain.HABITS["hung_piece"]
    assert c.principles == [explain.PRINCIPLES["early_queen"]]
    assert c.your_games == (
        "In your games this pattern (hung piece) happens 50 times per 100 games, 17% more "
        "often than your opponents. It is your #2 most costly pattern and was the worst "
        "move in 1,255 of your losses."
    )
    assert [q.text for q in c.quotes] == [BOOKS["hung_piece"][0], BOOKS["early_queen"][0]]
    assert "queen on h4" in c.as_text() and "queen came out" in c.as_text()


def test_explain_praise_none_and_why_only() -> None:
    ex = Explainer()
    board, j = judged(AFTER_E4_E5_NF3, "Nc6", best="Nc6", cls="best", margin=25.0)
    c = ex.explain(board, j)
    assert c is not None and c.praise and "only good move" in c.headline
    board, j = judged(AFTER_E4_E5_NF3, "Nc6", best="Nc6", cls="best", margin=3.0)
    assert ex.explain(board, j) is None
    board, j = judged(AFTER_E4_E5_NF3, "d6", best="Nc6", cls="good")
    assert ex.explain(board, j) is None

    board, j = judged(QUEEN_ON_D5, "Kf2", best="Nxd5", reply="Qd2+", tags=("missed_material",))
    hidden = ex.why_only(board, j)
    assert "Nxd5" not in hidden and "Qd2+" in hidden  # the better move stays a secret
    c = ex.explain(board, j)
    assert c is not None and c.your_games is None and c.quotes == []  # no stats, no books


def test_pattern_stats(ingested: Config) -> None:
    write_cache(ingested, fake_evals(ingested))
    derive_analysis(ingested)
    stats = explain.pattern_stats(ingested.paths.db_path)
    assert stats and sorted(row["rank"] for row in stats.values())[0] == 1
    assert explain.pattern_stats(ingested.paths.db_path.with_name("none.duckdb")) == {}


def _real_kb() -> KnowledgeBase | None:
    try:
        path = kb_path(load_config())
    except Exception:
        return None
    return KnowledgeBase(path) if path.exists() else None


@pytest.mark.integration
@pytest.mark.skipif(_real_kb() is None, reason="knowledge base not built")
def test_every_book_sentence_is_in_the_knowledge_base() -> None:
    kb = _real_kb()
    assert kb is not None
    missing = [t for texts in BOOKS.values() for t in texts if not kb.verify_quote(t)]
    assert missing == []
