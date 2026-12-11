"""The coach at the board: why a move was bad, what to do instead, and what the books say.

No language model is involved. Everything here is read off the position and the
engine's moves (the played move, the best move and the opponent's best reply, the
same three moves the mistake tags use), so every sentence can be checked on the board:

* **why**     — the primary mistake tag turned into a concrete sentence, naming the
  pieces and squares ("Bxf7+ wins your queen on d8");
* **better**  — the engine's move and line;
* **habit**   — the thinking habit that prevents this kind of error;
* **principles** — opening and positional rules of thumb the move broke, each a plain
  board test (queen out before the minor pieces, a flank pawn push in the opening, ...);
* **your games** — how often the same pattern costs the player in their real games;
* **from the books** — a passage on the theme from the knowledge base (Capablanca,
  Staunton, Wikipedia). Each theme is tied to a sentence chosen by hand, shown only
  after ``verify_quote`` finds it word for word, with the passage's citation.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess

from chesscoach.config import Config
from chesscoach.db import connect
from chesscoach.knowledge.index import KnowledgeBase, KnowledgeError, citation, kb_path
from chesscoach.patterns.tags import ONLY_MOVE_MARGIN, VALUES
from chesscoach.play.core import Judgement
from chesscoach.stats import profile
from chesscoach.stats.filters import GameFilter

ERRORS = ("inaccuracy", "mistake", "blunder")

HABITS: dict[str, str] = {
    "missed_mate": "When the enemy king is short of squares, look at every check first: "
    "checks, then captures, then threats.",
    "allowed_mate": "Every move, glance at your own king first: which checks does your "
    "opponent have, and can you meet each of them?",
    "hung_piece": "Before you let go of a piece, ask what your opponent can capture now. "
    "Check every piece that just lost a defender, not only the one you moved.",
    "losing_exchange": "Before you capture, count the whole sequence: who recaptures, and "
    "what is left on the board when the captures stop.",
    "allowed_fork": "Look at the squares the enemy knight and queen can reach next move. "
    "Don't leave two valuable pieces, or your king and a piece, where one move hits both.",
    "missed_material": "Each turn, scan for enemy pieces that are undefended or attacked "
    "more often than defended: free material is the easiest win.",
    "missed_tactic": "In sharp positions, go through all your checks and captures before "
    "playing a quiet move: the only good move is often a forcing one.",
    "tactical_other": "When pieces are attacked on both sides, slow down: list the checks, "
    "captures and threats for both players before you move.",
    "quiet_mistake": "No tactic decided this, it is about the plan. Ask which of your "
    "pieces is doing least, and whether your move improves it.",
}

# Theme -> sentences that appear word for word in the knowledge base.
BOOKS: dict[str, tuple[str, ...]] = {
    "hung_piece": (
        "En prise describes a piece or pawn exposed to a material-winning capture by the opponent.",
    ),
    "missed_material": (
        "Unprotected and exposed to capture. A hanging piece may also be said to be en prise.",
    ),
    "losing_exchange": (
        "A Rook is of the value of five Pawns and a fraction, and may be exchanged for a "
        "minor Piece and two Pawns.",
    ),
    "allowed_fork": (
        "A fork is a move that uses one piece to attack two or more of the opponent's "
        "pieces simultaneously, with the aim to achieve material advantage, since the "
        "opponent can counter only one of the threats.",
    ),
    "allowed_mate": (
        "During the middlegame, the king is often best protected in a corner behind its pawns.",
    ),
    "missed_mate": (
        "The first thing a student should do, is to familiarise himself with the power of "
        "the pieces. This can best be done by learning how to accomplish quickly some of "
        "the simple mates.",
    ),
    "missed_tactic": (
        "In chess, a tactic is a sequence of moves that each makes one or more immediate threats",
    ),
    "tactical_other": (
        "It is usually caused by some tactical oversight, whether due to time trouble, "
        "overconfidence, or carelessness.",
    ),
    "quiet_mistake": (
        "Chess strategy is the aspect of chess play concerned with evaluation of chess "
        "positions and setting goals and long-term plans for future play.",
    ),
    "early_queen": (
        "It is seldom good to bring the Q. into play early in the game, unless for some "
        "decisive blow, because she is so easily assailable by the opponent's minor "
        "Pieces, and in attacking her he brings his forces into action.",
    ),
    "flank_pawn": (
        "In the openings, whenever possible, pieces should be moved in preference to Pawns.",
        "The main thing is to develop the pieces quickly. Get them into play as fast as you can.",
    ),
    "king_in_centre": (
        "Castling is generally an important goal in the opening: it moves the king to "
        "safety away from the center files of the board",
    ),
    "castled_pawns": (
        "As a general rule, it is not advisable to move King's Knight's Pawn or Queen's "
        "Knight's Pawn early in the game.",
    ),
}

PRINCIPLES: dict[str, str] = {
    "early_queen": "The queen came out before your minor pieces: your opponent can develop "
    "while chasing it.",
    "flank_pawn": "A flank pawn move in the opening while minor pieces are still at home: "
    "develop and fight for the centre first.",
    "king_in_centre": "Your king is still in the centre: castling soon is usually the safest plan.",
    "castled_pawns": "A pawn move in front of your castled king loosens its shelter and "
    "leaves holes your opponent can use.",
    "rim_knight": "A knight on the edge of the board controls half as many squares as one "
    "in the centre.",
}


@dataclass(frozen=True)
class BookQuote:
    text: str
    cite: str


@dataclass
class Coaching:
    headline: str
    why: str = ""  # from the board: what went wrong
    better: str = ""  # the engine's better move and line
    habit: str = ""
    principles: list[str] = field(default_factory=list)
    your_games: str | None = None
    quotes: list[BookQuote] = field(default_factory=list)
    praise: bool = False

    def as_text(self) -> str:
        """Plain text, for PGN comments and the coaching history."""
        return " ".join(p for p in (self.why, *self.principles) if p)


class Explainer:
    """Turns a judged move into coaching; ``stats`` and ``kb`` are optional extras."""

    def __init__(
        self, stats: dict[str, dict[str, Any]] | None = None, kb: KnowledgeBase | None = None
    ) -> None:
        self.stats = stats or {}
        self.kb = kb

    @classmethod
    def for_config(cls, cfg: Config) -> Explainer:
        try:
            kb: KnowledgeBase | None = KnowledgeBase(kb_path(cfg))
        except KnowledgeError:
            kb = None
        return cls(pattern_stats(cfg.paths.db_path), kb)

    def explain(self, board: chess.Board, j: Judgement) -> Coaching | None:
        """Coaching for the move ``j`` judged in ``board`` (the position before it)."""
        if j.classification not in ERRORS:
            if (j.best_margin or 0.0) >= ONLY_MOVE_MARGIN and j.move == j.best_move:
                return Coaching(
                    headline=f"{j.san}: the only good move, well found!",
                    why=f"Every other move was at least {j.best_margin:.0f}% worse.",
                    praise=True,
                )
            return None
        tag = j.tags[0] if j.tags else "quiet_mistake"
        found = principles(board, j.move)
        return Coaching(
            headline=_headline(j),
            why=why(board, j, tag),
            better=_better(j, tag),
            habit=HABITS.get(tag, ""),
            principles=[PRINCIPLES[p] for p in found],
            your_games=self._your_games(tag),
            quotes=[q for theme in (tag, *found) for q in self._quotes(theme)][:2],
        )

    def why_only(self, board: chess.Board, j: Judgement) -> str:
        """What is wrong with a move, without giving away the better one."""
        tag = j.tags[0] if j.tags else "quiet_mistake"
        if tag in ("missed_mate", "missed_material", "missed_tactic", "quiet_mistake"):
            if j.reply_san:
                return f"After {j.san}, your opponent's best answer is {j.reply_san}."
            return f"There is a clearly better move than {j.san} here."
        return why(board, j, tag)

    def _your_games(self, tag: str) -> str | None:
        row = self.stats.get(tag)
        if not row or not row.get("per_100_games"):
            return None
        vs = row.get("vs_opponents")
        if vs is None or vs != vs:  # NaN: opponents never made this error
            compared = ""
        elif vs >= 1.1:
            compared = f", {vs - 1:.0%} more often than your opponents"
        elif vs <= 0.9:
            compared = f", {1 - vs:.0%} less often than your opponents"
        else:
            compared = ", about as often as your opponents"
        return (
            f"In your games this pattern ({tag.replace('_', ' ')}) happens "
            f"{row['per_100_games']:.0f} times per 100 games{compared}. It is your "
            f"#{row['rank']} most costly pattern and was the worst move in "
            f"{int(row['decided_losses']):,} of your losses."
        )

    def _quotes(self, theme: str) -> list[BookQuote]:
        if self.kb is None:
            return []
        return [q for text in BOOKS.get(theme, ()) if (q := _verified(self.kb.path, text))]


@functools.lru_cache(maxsize=64)
def _verified(path: Path, text: str) -> BookQuote | None:
    hits = KnowledgeBase(path).verify_quote(text)
    return BookQuote(text, citation(hits[0])) if hits else None


def pattern_stats(db_path: Path) -> dict[str, dict[str, Any]]:
    """The player's mistake patterns, ranked by cost (see ``profile.weaknesses``)."""
    try:
        with connect(db_path, read_only=True) as con:
            df = profile.weaknesses(con, GameFilter())
    except Exception:  # no analysed games yet: coaching works without it
        return {}
    return {
        str(row["tag"]): {**{str(k): v for k, v in row.items()}, "rank": rank}
        for rank, row in enumerate(df.to_dict("records"), start=1)
    }


# --- reading the board --------------------------------------------------------------------


def why(board: chess.Board, j: Judgement, tag: str) -> str:
    """One concrete sentence about what went wrong, from the three moves."""
    me = board.turn
    after = board.copy(stack=False)
    after.push(j.move)
    reply = j.reply if j.reply is not None and after.is_legal(j.reply) else None

    if tag == "missed_mate":
        return f"You had a forced mate: {j.best_line_san}."
    if tag == "allowed_mate":
        return f"{j.san} allows a forced mate: {j.reply_line_san or j.reply_san}."
    if tag == "hung_piece" and reply is not None:
        sq = reply.to_square
        victim = after.piece_at(sq)
        if victim is not None and victim.color == me:
            name = f"{_name(victim)} on {chess.square_name(sq)}"
            defended = bool(after.attackers(me, sq))
            how = "by a cheaper piece" if defended else "and nothing defends it"
            if sq == j.move.to_square:
                return f"{j.san} puts your {name} where {j.reply_san} wins it, {how}."
            if j.move.from_square in board.attackers(me, sq) and not defended:
                return (
                    f"{j.san} takes away the only defender of your {name}: {j.reply_san} wins it."
                )
            return f"{j.san} leaves your {name} hanging: {j.reply_san} wins it, {how}."
    if tag == "losing_exchange":
        mover = board.piece_at(j.move.from_square)
        taken = board.piece_at(j.move.to_square) or (
            chess.Piece(chess.PAWN, not me) if board.is_en_passant(j.move) else None
        )
        if mover and taken:
            back = f": {j.reply_san} recaptures" if j.reply_san else ""
            return (
                f"You took a {_name(taken)} with your {_name(mover)}, but the trade costs "
                f"you more than you won{back}."
            )
    if tag == "allowed_fork" and reply is not None:
        forked = after.copy(stack=False)
        forked.push(reply)
        targets = [
            sq
            for sq in forked.attacks(reply.to_square)
            if (p := forked.piece_at(sq)) is not None
            and p.color == me
            and (p.piece_type == chess.KING or VALUES[p.piece_type] >= 3)
        ]
        if len(targets) >= 2:
            names = " and ".join(
                f"{_name(forked.piece_at(sq))} on {chess.square_name(sq)}" for sq in targets[:3]
            )
            return f"{j.reply_san} attacks your {names} at once: you can save only one."
    if tag == "missed_material":
        target = board.piece_at(j.best_move.to_square)
        if target is not None and target.color != me:
            free = "" if board.attackers(not me, j.best_move.to_square) else " for free"
            return (
                f"{j.best_san} would have won the {_name(target)} on "
                f"{chess.square_name(j.best_move.to_square)}{free}."
            )
    if tag == "missed_tactic":
        kind = "a check" if board.gives_check(j.best_move) else "a capture"
        return f"{j.best_san} was the only good move here, and it was forcing ({kind})."
    if tag == "quiet_mistake":
        return (
            f"Nothing tactical went wrong: {j.san} just does less for your position than "
            f"{j.best_san}."
        )
    if j.reply_san:
        return f"The tactics after {j.san} favour your opponent: {j.reply_line_san or j.reply_san}."
    return f"{j.san} gives your opponent the upper hand."


def principles(board: chess.Board, move: chess.Move) -> list[str]:
    """Opening and positional rules of thumb this move breaks (plain board tests)."""
    me = board.turn
    piece = board.piece_at(move.from_square)
    if piece is None:
        return []
    found = []
    opening = board.fullmove_number <= 12
    home = chess.BB_RANK_1 if me == chess.WHITE else chess.BB_RANK_8
    minors_home = chess.popcount((board.knights | board.bishops) & board.occupied_co[me] & home)
    if opening and piece.piece_type == chess.QUEEN and minors_home >= 3:
        found.append("early_queen")
    if (
        opening
        and piece.piece_type == chess.PAWN
        and chess.square_file(move.from_square) in (0, 1, 6, 7)
        and minors_home >= 3
    ):
        found.append("flank_pawn")
    king = board.king(me)
    if (
        10 <= board.fullmove_number <= 25
        and king == (chess.E1 if me == chess.WHITE else chess.E8)
        and board.has_castling_rights(me)
        and piece.piece_type != chess.KING
    ):
        found.append("king_in_centre")
    if (
        king == (chess.G1 if me == chess.WHITE else chess.G8)
        and piece.piece_type == chess.PAWN
        and chess.square_file(move.from_square) in (5, 6, 7)
        and chess.popcount(board.occupied) > 20
    ):
        found.append("castled_pawns")
    if (
        piece.piece_type == chess.KNIGHT
        and chess.square_file(move.to_square) in (0, 7)
        and chess.popcount(board.occupied) > 12
    ):
        found.append("rim_knight")
    return found


def _headline(j: Judgement) -> str:
    if j.classification == "inaccuracy":
        return f"{j.san} is an inaccuracy: it costs {j.win_loss:.0f}% winning chances."
    return (
        f"{j.san} is a {j.classification}: your winning chances drop from "
        f"{j.win_before:.0f}% to {j.win_after:.0f}%."
    )


def _better(j: Judgement, tag: str) -> str:
    if tag == "missed_mate":
        return ""  # the mating line is already the explanation
    return f"Better was {j.best_san}. Engine line: {j.best_line_san}"


def _name(piece: chess.Piece | None) -> str:
    return chess.piece_name(piece.piece_type) if piece else "piece"
