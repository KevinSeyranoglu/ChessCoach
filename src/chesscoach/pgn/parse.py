"""Parse one raw Chess.com game record into a game row and its move rows.

Times are naive UTC datetimes. Perspective columns (``my_*``, ``opp_*``,
``is_mine``) are relative to the configured username. Positions are keyed by
their Polyglot Zobrist hash, so the same position reached in different games
(or move orders) shares one key — the engine analyses it once.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import unquote

import chess
import chess.pgn
import chess.polyglot

DRAW_CODES = frozenset(
    {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}
)
LOSS_CODES = frozenset(
    {
        "checkmated",
        "resigned",
        "timeout",
        "abandoned",
        "lose",
        "kingofthehill",
        "threecheck",
        "bughousepartnerlose",
    }
)
# Chess.com counts neither side's record for an aborted game; it is not a loss.
ABORTED = "aborted"

# A word that closes the opening's family name in Chess.com ECOUrl slugs, e.g.
# "Closed-Sicilian-Defense-Grand-Prix-Attack" -> family "Closed Sicilian Defense".
_FAMILY_END = frozenset(
    {"Defense", "Defence", "Opening", "Game", "Gambit", "Attack", "System", "Countergambit"}
)
_MOVE_SEGMENT = re.compile(r"^\d+\.")
_PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

# Phase heuristic: endgame once at most this many non-pawn, non-king pieces remain;
# opening for the first OPENING_PLIES half-moves otherwise.
ENDGAME_MAX_PIECES = 6
OPENING_PLIES = 20


class ParseError(ValueError):
    """The raw record cannot be turned into a valid game."""


@dataclass(frozen=True, slots=True)
class GameRow:
    game_id: str
    url: str
    source_month: str
    start_time: datetime | None
    end_time: datetime
    duration_s: int | None
    time_class: str
    time_control: str
    base_s: int | None
    inc_s: int | None
    rated: bool
    rules: str
    is_standard: bool
    white: str
    black: str
    white_elo: int | None
    black_elo: int | None
    white_result: str
    black_result: str
    result: str
    termination: str | None
    end_reason: str
    my_color: str
    my_outcome: str
    my_score: float | None
    my_elo: int | None
    opp_elo: int | None
    opponent: str
    my_accuracy: float | None
    opp_accuracy: float | None
    eco: str | None
    opening_name: str | None
    opening_family: str | None
    eco_url: str | None
    initial_fen: str | None
    ply_count: int
    pgn: str


@dataclass(frozen=True, slots=True)
class MoveRow:
    game_id: str
    ply: int
    color: str
    is_mine: bool
    san: str
    uci: str
    piece: str
    is_capture: bool
    is_check: bool
    is_castle: bool
    promotion: str | None
    position_before: int
    position_after: int
    clock_s: float | None
    time_spent_s: float | None
    phase: str
    material_balance: int


@dataclass(frozen=True, slots=True)
class ParsedGame:
    game: GameRow
    moves: list[MoveRow]
    positions: dict[int, str]  # Zobrist key -> EPD


def parse_game(raw: dict[str, Any], username: str, source_month: str) -> ParsedGame:
    try:
        game_id = str(raw["uuid"])
        url = str(raw["url"])
        end_time = datetime.fromtimestamp(int(raw["end_time"]), UTC).replace(tzinfo=None)
        white, black = raw["white"], raw["black"]
        white_name, black_name = str(white["username"]), str(black["username"])
        white_code, black_code = str(white["result"]), str(black["result"])
        time_control = str(raw["time_control"])
        time_class = str(raw["time_class"])
        rules = str(raw.get("rules", "chess"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ParseError(f"missing or invalid field: {exc}") from exc

    user = username.lower()
    if white_name.lower() == user:
        my_color, my_code, opp_code, opponent = "white", white_code, black_code, black_name
    elif black_name.lower() == user:
        my_color, my_code, opp_code, opponent = "black", black_code, white_code, white_name
    else:
        raise ParseError(f"{username} is not a player in game {game_id}")

    pgn_text = str(raw.get("pgn") or "")
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ParseError("empty PGN")
    if game.errors:
        raise ParseError(f"PGN error: {game.errors[0]}")
    headers = game.headers

    base_s, inc_s = parse_time_control(time_control)
    my_outcome, my_score, end_reason = _outcome(my_code, opp_code)
    moves, positions = _moves(game, game_id, my_color, base_s, inc_s or 0)
    start_time = _start_time(headers)
    eco_url = headers.get("ECOUrl") or raw.get("eco")
    opening_name, opening_family = opening_from_eco_url(eco_url)
    accuracies = raw.get("accuracies") or {}
    white_elo, black_elo = _int_or_none(white.get("rating")), _int_or_none(black.get("rating"))
    my_white = my_color == "white"

    row = GameRow(
        game_id=game_id,
        url=url,
        source_month=source_month,
        start_time=start_time,
        end_time=end_time,
        duration_s=int((end_time - start_time).total_seconds()) if start_time else None,
        time_class=time_class,
        time_control=time_control,
        base_s=base_s,
        inc_s=inc_s,
        rated=bool(raw.get("rated", False)),
        rules=rules,
        is_standard=rules == "chess" and "FEN" not in headers,
        white=white_name,
        black=black_name,
        white_elo=white_elo,
        black_elo=black_elo,
        white_result=white_code,
        black_result=black_code,
        result=headers.get("Result", "*"),
        termination=headers.get("Termination"),
        end_reason=end_reason,
        my_color=my_color,
        my_outcome=my_outcome,
        my_score=my_score,
        my_elo=white_elo if my_white else black_elo,
        opp_elo=black_elo if my_white else white_elo,
        opponent=opponent,
        my_accuracy=_float_or_none(accuracies.get(my_color)),
        opp_accuracy=_float_or_none(accuracies.get("black" if my_white else "white")),
        eco=headers.get("ECO"),
        opening_name=opening_name,
        opening_family=opening_family,
        eco_url=str(eco_url) if eco_url else None,
        initial_fen=headers.get("FEN"),
        ply_count=len(moves),
        pgn=pgn_text,
    )
    return ParsedGame(row, moves, positions)


def parse_time_control(time_control: str) -> tuple[int | None, int | None]:
    """'180' -> (180, 0); '120+1' -> (120, 1); daily '1/86400' -> (None, None)."""
    if "/" in time_control:
        return None, None
    base, _, inc = time_control.partition("+")
    try:
        return int(base), int(inc or 0)
    except ValueError as exc:
        raise ParseError(f"unrecognised time control {time_control!r}") from exc


def opening_from_eco_url(url: str | None) -> tuple[str | None, str | None]:
    """Opening name and family from a Chess.com ECOUrl, dropping the trailing moves."""
    if not url:
        return None, None
    slug = unquote(str(url).rstrip("/").rsplit("/", 1)[-1])
    words: list[str] = []
    for segment in slug.split("-"):
        if _MOVE_SEGMENT.match(segment):
            break
        if segment:
            words.append(segment)
    if not words or words == ["Undefined"]:
        return None, None
    family: list[str] = []
    for word in words:
        family.append(word)
        if word in _FAMILY_END:
            break
    return " ".join(words), " ".join(family)


def game_phase(board: chess.Board, ply: int) -> str:
    pieces = chess.popcount(board.occupied & ~board.pawns & ~board.kings)
    if pieces <= ENDGAME_MAX_PIECES:
        return "endgame"
    return "opening" if ply <= OPENING_PLIES else "middlegame"


def material_balance(board: chess.Board) -> int:
    """White material minus Black material, in pawns."""
    return sum(
        value
        * (
            chess.popcount(board.pieces_mask(piece, chess.WHITE))
            - chess.popcount(board.pieces_mask(piece, chess.BLACK))
        )
        for piece, value in _PIECE_VALUES.items()
    )


def _moves(
    game: chess.pgn.Game, game_id: str, my_color: str, base_s: int | None, inc_s: int
) -> tuple[list[MoveRow], dict[int, str]]:
    board = game.board()
    key_before = chess.polyglot.zobrist_hash(board)
    positions = {key_before: board.epd()}
    # Clock before each side's first move is the base time.
    last_clock: dict[bool, float | None] = {chess.WHITE: base_s, chess.BLACK: base_s}
    rows: list[MoveRow] = []

    for ply, node in enumerate(game.mainline(), start=1):
        move = node.move
        mover = board.turn
        piece = board.piece_type_at(move.from_square)
        san = board.san(move)
        is_capture = board.is_capture(move)
        is_castle = board.is_castling(move)
        board.push(move)

        key_after = chess.polyglot.zobrist_hash(board)
        positions.setdefault(key_after, board.epd())
        # Daily games (base_s None) carry per-move deadlines, not a running clock.
        clock = node.clock() if base_s is not None else None
        spent = None
        previous = last_clock[mover]
        if clock is not None and previous is not None:
            # Increment is added after the move, so it is part of what was available.
            spent = max(0.0, previous + inc_s - clock)
        last_clock[mover] = clock

        color = "white" if mover == chess.WHITE else "black"
        rows.append(
            MoveRow(
                game_id=game_id,
                ply=ply,
                color=color,
                is_mine=color == my_color,
                san=san,
                uci=move.uci(),
                piece=chess.piece_symbol(piece).upper() if piece else "?",
                is_capture=is_capture,
                is_check=board.is_check(),
                is_castle=is_castle,
                promotion=chess.piece_symbol(move.promotion) if move.promotion else None,
                position_before=key_before,
                position_after=key_after,
                clock_s=clock,
                time_spent_s=spent,
                phase=game_phase(board, ply),
                material_balance=material_balance(board),
            )
        )
        key_before = key_after
    return rows, positions


def _outcome(my_code: str, opp_code: str) -> tuple[str, float | None, str]:
    """(my_outcome, my_score, end_reason) from Chess.com per-player result codes."""
    if my_code == "win":
        return "win", 1.0, opp_code
    if my_code in DRAW_CODES:
        return "draw", 0.5, my_code
    if my_code == ABORTED:
        return "aborted", None, ABORTED
    if my_code in LOSS_CODES:
        return "loss", 0.0, my_code
    raise ParseError(f"unknown result code {my_code!r}")


def _start_time(headers: chess.pgn.Headers) -> datetime | None:
    date, time = headers.get("UTCDate"), headers.get("UTCTime")
    if not date or not time:
        return None
    try:
        return datetime.strptime(f"{date} {time}", "%Y.%m.%d %H:%M:%S")
    except ValueError:
        return None


def _int_or_none(value: Any) -> int | None:
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _float_or_none(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None
