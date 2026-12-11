"""Explain *why* a move was bad, from the board and the engine's moves.

The engine says how much a move cost; these tags say what kind of error it was.
Each tag is a plain board fact about three moves — the move played, the engine's
best move, and the opponent's best reply (the refutation) — so every tag can be
checked by hand on the position. Tags are only computed for moves the engine
already judged inaccurate or worse, so "the reply captures a piece" means the
capture is part of why the move lost value, not a routine recapture.

A move can carry several tags; ``TAGS`` is in priority order and the first tag a
move gets is its primary tag. Every candidate move gets at least one tag: if no
specific pattern applies it is ``quiet_mistake`` (no capture or check anywhere
in the three moves — usually a positional or planning error) or ``tactical_other``.

Material values are the usual 1/3/3/5/9. "Undefended" means the owner has no
piece attacking the square (pins and x-rays are not modelled). Material tags are
net: a piece left hanging, or a capture missed, only counts when it is worth more
than whatever the played move captured itself.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import chess

VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}
MIN_PIECE_VALUE = 3  # "hanging piece" / "missed material" are about pieces, not pawns
ONLY_MOVE_MARGIN = 20.0  # win% gap between best and second-best move

TAGS: dict[str, str] = {
    "missed_mate": "Had a forced mate and played a move that lost it",
    "allowed_mate": "Allowed the opponent a forced mate",
    "hung_piece": "Left a piece en prise: the reply wins it (undefended, or by a cheaper piece)",
    "losing_exchange": "Captured, and the recapture cost more than was taken",
    "allowed_fork": "The refutation attacks two or more valuable pieces at once",
    "missed_material": "The best move won a piece (undefended, or by a cheaper piece)",
    "missed_tactic": "Missed the only good move, and it was forcing (check or capture)",
    "tactical_other": "Other error involving checks or captures",
    "quiet_mistake": "No checks or captures involved: a positional or planning error",
}


@dataclass(frozen=True)
class MoveContext:
    epd: str  # position before the move
    played: str  # UCI
    best: str | None  # engine's best move in that position
    reply: str | None  # engine's best reply after the played move
    mate_before: int | None  # mover POV: >0 mover mates, <0 mover is mated
    mate_after: int | None
    missed_mate: bool
    best_margin: float | None  # win% of best minus second-best move


def tag_move(ctx: MoveContext) -> list[str]:
    """Tags for one inaccurate move, in priority order (never empty)."""
    board, _ = chess.Board.from_epd(ctx.epd)
    me = board.turn
    played = chess.Move.from_uci(ctx.played)
    took = _captured_value(board, played)
    best = _legal(board, ctx.best)
    found: set[str] = set()

    if ctx.missed_mate:
        found.add("missed_mate")
    already_mated = ctx.mate_before is not None and ctx.mate_before < 0
    if ctx.mate_after is not None and ctx.mate_after < 0 and not already_mated:
        found.add("allowed_mate")

    after = board.copy(stack=False)
    after.push(played)
    reply = _legal(after, ctx.reply)
    if reply is not None:
        found.update(_refutation_tags(board, played, after, reply, me, took))

    if best is not None and best != played:
        if _wins_piece(board, best) and _captured_value(board, best) > took:
            found.add("missed_material")
        elif (
            _forcing(board, best)
            and ctx.best_margin is not None
            and ctx.best_margin >= ONLY_MOVE_MARGIN
        ):
            found.add("missed_tactic")

    if not found:
        moves = [(board, played), (board, best), (after, reply)]
        quiet = not any(m is not None and _forcing(b, m) for b, m in moves)
        found.add("quiet_mistake" if quiet else "tactical_other")
    return [t for t in TAGS if t in found]


def _refutation_tags(
    board: chess.Board,
    played: chess.Move,
    after: chess.Board,
    reply: chess.Move,
    me: chess.Color,
    took: int,
) -> set[str]:
    tags: set[str] = set()
    if after.is_capture(reply):
        taken = _captured_value(after, reply)
        capturer = _value(after, reply.from_square)
        if board.is_capture(played) and reply.to_square == played.to_square:
            moved = (
                VALUES[played.promotion] if played.promotion else _value(board, played.from_square)
            )
            if moved > took:
                tags.add("losing_exchange")
        elif (
            taken >= MIN_PIECE_VALUE
            and taken > took
            and (capturer < taken or not after.is_attacked_by(me, reply.to_square))
        ):
            tags.add("hung_piece")

    forked = after.copy(stack=False)
    forked.push(reply)
    attacker = _value(forked, reply.to_square)
    targets = 0
    for square in forked.attacks(reply.to_square):
        piece = forked.piece_at(square)
        if piece is None or piece.color != me:
            continue
        value = VALUES[piece.piece_type]
        if (
            piece.piece_type == chess.KING
            or value > attacker
            or (value >= MIN_PIECE_VALUE and not forked.is_attacked_by(me, square))
        ):
            targets += 1
    if targets >= 2:
        tags.add("allowed_fork")
    return tags


def _wins_piece(board: chess.Board, move: chess.Move) -> bool:
    if not board.is_capture(move):
        return False
    taken = _captured_value(board, move)
    defended = board.is_attacked_by(not board.turn, move.to_square)
    return taken >= MIN_PIECE_VALUE and (_value(board, move.from_square) < taken or not defended)


def _forcing(board: chess.Board, move: chess.Move) -> bool:
    return board.is_capture(move) or board.gives_check(move)


def _captured_value(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        return VALUES[chess.PAWN]
    piece = board.piece_at(move.to_square)
    return VALUES[piece.piece_type] if piece else 0


def _value(board: chess.Board, square: chess.Square) -> int:
    piece = board.piece_at(square)
    return VALUES[piece.piece_type] if piece else 0


def _legal(board: chess.Board, uci: str | None) -> chess.Move | None:
    if not uci:
        return None
    move = chess.Move.from_uci(uci)
    return move if board.is_legal(move) else None


# (game_id, ply, epd, played, best, reply, mate_before, mate_after, missed_mate, best_margin)
TagInput = tuple[
    str, int, str, str, str | None, str | None, int | None, int | None, bool, float | None
]


def tag_rows(rows: Iterable[TagInput]) -> list[tuple[str, int, str, int]]:
    """(game_id, ply, tag, tag_rank) for a batch of moves; picklable for worker pools."""
    out: list[tuple[str, int, str, int]] = []
    for game_id, ply, epd, played, best, reply, mb, ma, missed, margin in rows:
        tags = tag_move(MoveContext(epd, played, best, reply, mb, ma, missed, margin))
        out.extend((game_id, ply, tag, rank) for rank, tag in enumerate(tags, start=1))
    return out
