"""Engine pieces for training games: analysis, a human-like opponent, move judging.

The opponent
------------
Stockfish's own strength limit stops at about 1320 (``UCI_Elo``), and its "Skill
Level" weakens it in ways that do not look human. Instead the opponent copies how
real players of the target rating choose moves, measured on this player's own
opponents: for each game phase, the share of best / excellent / good / inaccurate /
mistaken / blundering moves (``Style``, from ``move_facts``). Each turn it evaluates
every legal move, draws a quality class (with weights calibrated so the resulting mix
matches the target, see ``calibrate``) and plays a move of that class (smaller losses
preferred within a class). So a "1000" opponent blunders
about as often, and in the same phases, as the 1000-rated players the user meets.
Where the position occurred in the player's own games, the opponent instead plays what
those real opponents played there, weighted by frequency (``opponent_book``) — so the
openings are the ones the player actually faces, not engine oddities like 1.e4 g5.

Judging the player's move uses the same arithmetic as the game analysis
(``scores.assess_move``) and the same board-based tags (``patterns.tags``).
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.engine
import chess.polyglot
import duckdb

from chesscoach.config import ClassificationConfig
from chesscoach.engine.scores import Eval, assess_move, win_percent
from chesscoach.patterns.tags import MoveContext, tag_move
from chesscoach.pgn.parse import game_phase

CLASSES = ("best", "excellent", "good", "inaccuracy", "mistake", "blunder")
PHASES = ("opening", "middlegame", "endgame")
MIN_STYLE_MOVES = 5_000  # widen the rating window until at least this many moves


@dataclass(frozen=True)
class Line:
    move: chess.Move
    eval: Eval  # side to move's point of view
    win: float  # side to move's win%
    pv: tuple[chess.Move, ...] = ()


def analyse(
    engine: chess.engine.SimpleEngine, board: chess.Board, *, nodes: int, multipv: int
) -> list[Line]:
    """Top lines, best first, from the side to move's point of view."""
    if board.is_game_over():
        return []
    infos = engine.analyse(
        board,
        chess.engine.Limit(nodes=nodes),
        multipv=max(1, min(multipv, board.legal_moves.count())),
    )
    lines = []
    for info in infos:
        pv = tuple(info.get("pv", ()))
        if not pv:
            continue
        score = info["score"].relative
        ev = Eval(mate=score.mate()) if score.is_mate() else Eval(cp=score.score())
        lines.append(Line(pv[0], ev, win_percent(ev), pv))
    return lines


def position_eval(engine: chess.engine.SimpleEngine, board: chess.Board, nodes: int) -> Line | None:
    """Eval of a position (side to move POV); terminal positions need no engine."""
    if board.is_checkmate():
        return Line(chess.Move.null(), Eval(mate=0), 0.0)
    if board.is_game_over():
        return Line(chess.Move.null(), Eval(cp=0), 50.0)
    lines = analyse(engine, board, nodes=nodes, multipv=1)
    return lines[0] if lines else None


def phase_of(board: chess.Board) -> str:
    """The game import's phase rule, applied to the position about to be played."""
    return game_phase(board, board.ply() + 1)


# --- the opponent --------------------------------------------------------------------------


@dataclass(frozen=True)
class Style:
    """Share of each move-quality class per phase for players around ``rating``.

    ``weights`` are the class weights the opponent actually draws with: calibrated so
    that, given which classes real positions offer (not every position has a "good" or
    a "blundering" move), the mix of moves it plays matches ``shares``. Without them
    (``None``) the shares are used directly, which makes the opponent too strong.
    """

    rating: int
    shares: dict[str, dict[str, float]]  # phase -> class -> share
    moves: int  # sample size behind it (0 = built-in fallback)
    window: int  # ± rating window used
    weights: dict[str, dict[str, float]] | None = None

    def calibrated(self) -> Style:
        sets = availability()
        weights = {p: calibrate(self.shares[p], sets.get(p, [])) for p in PHASES}
        return Style(self.rating, self.shares, self.moves, self.window, weights)

    @classmethod
    def fallback(cls, rating: int = 1000) -> Style:
        """Used without data: roughly a 1000-rated online player (measured on this project)."""
        shares = {
            "opening": [0.35, 0.27, 0.19, 0.11, 0.05, 0.03],
            "middlegame": [0.37, 0.19, 0.15, 0.12, 0.09, 0.08],
            "endgame": [0.40, 0.38, 0.10, 0.05, 0.03, 0.04],
        }
        table = {p: dict(zip(CLASSES, v, strict=True)) for p, v in shares.items()}
        return cls(rating, table, 0, 0).calibrated()


OWN_WINDOW = 75


def own_ratings(con: duckdb.DuckDBPyConnection, step: int = 50) -> list[int]:
    """Ratings whose style can be measured within ±OWN_WINDOW of the player's opponents.

    Further out ``load_style`` would have to widen its window so far that the style
    really belongs to weaker players, so the page does not offer those ratings.
    """
    rows = con.execute(
        """
        SELECT g.opp_pre_elo, count(*)
        FROM move_facts mf JOIN game_facts g USING (game_id)
        WHERE NOT mf.is_mine AND g.is_standard AND g.time_class IN ('blitz', 'rapid')
          AND g.opp_pre_elo IS NOT NULL
        GROUP BY ALL
        """
    ).fetchall()
    out = []
    for rating in range(100, 3001, step):
        near = sum(int(n) for elo, n in rows if abs(int(elo) - rating) <= OWN_WINDOW)
        if near >= MIN_STYLE_MOVES:
            out.append(rating)
    return out


def load_style(con: duckdb.DuckDBPyConnection, rating: int) -> Style:
    """Measure the style of the player's opponents rated close to ``rating``."""
    for window in (OWN_WINDOW, 150, 250, 400):
        rows = con.execute(
            """
            SELECT mf.phase, mf.classification, count(*)
            FROM move_facts mf JOIN game_facts g USING (game_id)
            WHERE NOT mf.is_mine AND g.is_standard
              AND g.opp_pre_elo BETWEEN ? AND ?
              AND g.time_class IN ('blitz', 'rapid')
            GROUP BY ALL
            """,
            [rating - window, rating + window],
        ).fetchall()
        total = sum(int(n) for *_, n in rows)
        if total >= MIN_STYLE_MOVES:
            counts: dict[str, dict[str, float]] = {p: dict.fromkeys(CLASSES, 0.0) for p in PHASES}
            for phase, cls_, n in rows:
                counts[phase][cls_] += int(n)
            shares = {
                p: {c: v / (sum(counts[p].values()) or 1.0) for c, v in counts[p].items()}
                for p in PHASES
            }
            return Style(rating, shares, total, window).calibrated()
    return Style.fallback(rating)


AVAILABILITY_FILE = Path(__file__).with_name("availability.json")


def availability() -> dict[str, list[frozenset[str]]]:
    """Which classes real positions offer, per phase (from ``availability.json``)."""
    raw = json.loads(AVAILABILITY_FILE.read_text(encoding="utf-8"))["positions"]
    return {
        phase: [frozenset(CLASSES[int(ch)] for ch in entry) for entry in entries]
        for phase, entries in raw.items()
    }


def calibrate(
    target: dict[str, float], sets: Sequence[frozenset[str]], iterations: int = 500
) -> dict[str, float]:
    """Class weights whose choices, over positions offering ``sets``, match ``target``.

    The opponent picks a class with probability proportional to its weight among the
    classes the position offers; iterative proportional fitting adjusts the weights
    until the resulting mix equals the target (or as close as the positions allow).
    """
    weights = {c: max(target.get(c, 0.0), 1e-6) for c in CLASSES}
    if not sets:
        return weights
    for _ in range(iterations):
        produced = dict.fromkeys(CLASSES, 0.0)
        for available in sets:
            total = sum(weights[c] for c in available)
            for c in available:
                produced[c] += weights[c] / total
        for c in CLASSES:
            share = produced[c] / len(sets)
            if share > 0 and target.get(c, 0.0) > 0:
                weights[c] *= target[c] / share
        norm = sum(weights.values())
        weights = {c: w / norm for c, w in weights.items()}
    return weights


BOOK_MIN_GAMES = 3  # use real opponents' choices in a position seen at least this often


def opponent_book(
    con: duckdb.DuckDBPyConnection, board: chess.Board
) -> list[tuple[chess.Move, int]]:
    """What the player's real opponents played in this exact position, and how often.

    Positions are matched by Zobrist key, so this works from any move order. Only moves
    by opponents count: the engine plays the openings the player actually meets.
    """
    rows = con.execute(
        """
        SELECT uci, count(*) FROM moves
        WHERE position_before = ? AND NOT is_mine
        GROUP BY uci
        """,
        [chess.polyglot.zobrist_hash(board)],
    ).fetchall()
    out = []
    for uci, n in rows:
        move = chess.Move.from_uci(str(uci))
        if move in board.legal_moves:
            out.append((move, int(n)))
    return out if sum(n for _, n in out) >= BOOK_MIN_GAMES else []


def move_class(loss: float, is_best: bool, t: ClassificationConfig) -> str:
    if is_best or loss == 0:
        return "best"
    for name, bound in (
        ("excellent", t.excellent),
        ("good", t.good),
        ("inaccuracy", t.inaccuracy),
        ("mistake", t.mistake),
    ):
        if loss <= bound:
            return name
    return "blunder"


def choose_move(
    lines: Sequence[Line],
    phase: str,
    style: Style,
    rng: random.Random,
    t: ClassificationConfig | None = None,
) -> tuple[chess.Move, str]:
    """Pick a move whose quality class follows ``style`` for this phase.

    ``lines`` should cover all legal moves, best first. If no move of the drawn class
    exists, the nearest class towards "best" is used, so a position with no way to
    blunder simply yields a decent move.
    """
    t = t or ClassificationConfig()
    if not lines:
        raise ValueError("no legal moves")
    best = lines[0].win
    by_class: dict[str, list[tuple[Line, float]]] = {c: [] for c in CLASSES}
    for i, line in enumerate(lines):
        loss = max(0.0, best - line.win)
        by_class[move_class(loss, i == 0, t)].append((line, loss))

    table = style.weights if style.weights is not None else style.shares
    probs = table.get(phase) or table["middlegame"]
    offered = [c for c in CLASSES if by_class[c]]
    if sum(probs[c] for c in offered) > 0:
        cls_ = rng.choices(offered, weights=[probs[c] for c in offered])[0]
    else:  # the style never plays what this position offers: take the best on offer
        cls_ = offered[0]
    candidates = by_class[cls_]
    weights = [math.exp(-loss / 10.0) for _, loss in candidates]
    return rng.choices([ln for ln, _ in candidates], weights=weights)[0].move, cls_


# --- judging the player's move --------------------------------------------------------------


@dataclass
class Judgement:
    move: chess.Move
    san: str
    classification: str
    win_before: float
    win_after: float
    win_loss: float
    best_move: chess.Move
    best_san: str
    best_line_san: str
    reply: chess.Move | None
    reply_san: str | None
    tags: list[str] = field(default_factory=list)
    reply_line_san: str = ""  # the opponent's best line after the move
    best_margin: float | None = None  # win% of the best move minus the second best

    @property
    def is_error(self) -> bool:
        return self.classification in ("mistake", "blunder")


def judge(
    board: chess.Board,
    move: chess.Move,
    before: Sequence[Line],
    after: Line | None,
    t: ClassificationConfig | None = None,
) -> Judgement:
    """How good ``move`` is in ``board`` (judged before it is played).

    ``before``: lines for ``board`` (best first, ideally 2+); ``after``: the best line
    in the position after ``move`` (its move is the opponent's best reply).
    """
    t = t or ClassificationConfig()
    best = before[0]
    after_board = board.copy(stack=False)
    after_board.push(move)
    after_eval = after.eval if after is not None else Eval(cp=0)
    q = assess_move(best.eval, after_eval, move == best.move, t)
    second = before[1].win if len(before) > 1 else None
    reply = after.move if after is not None and after.move != chess.Move.null() else None
    mate_before = best.eval.mate
    mate_after = -after_eval.mate if after_eval.mate is not None else None
    kept_mate = mate_after is not None and mate_after >= 0
    missed_mate = bool(mate_before is not None and mate_before > 0 and not kept_mate)
    tags: list[str] = []
    if q.classification in ("inaccuracy", "mistake", "blunder") or missed_mate:
        tags = tag_move(
            MoveContext(
                epd=board.epd(),
                played=move.uci(),
                best=best.move.uci(),
                reply=reply.uci() if reply else None,
                mate_before=mate_before,
                mate_after=mate_after,
                missed_mate=missed_mate,
                best_margin=(best.win - second) if second is not None else None,
            )
        )
    return Judgement(
        move=move,
        san=board.san(move),
        classification=q.classification,
        win_before=q.win_before,
        win_after=q.win_after,
        win_loss=q.win_loss,
        best_move=best.move,
        best_san=board.san(best.move),
        best_line_san=board.variation_san(list(best.pv[:8])) if best.pv else board.san(best.move),
        reply=reply,
        reply_san=after_board.san(reply) if reply and after_board.is_legal(reply) else None,
        tags=tags,
        reply_line_san=_line_san(after_board, after.pv if after is not None else ()),
        best_margin=(best.win - second) if second is not None else None,
    )


def _line_san(board: chess.Board, pv: Sequence[chess.Move], plies: int = 8) -> str:
    """SAN of a line, stopping quietly at the first move that is not legal."""
    line = board.copy(stack=False)
    sans = []
    for move in pv[:plies]:
        if not line.is_legal(move):
            break
        sans.append(line.san(move))
        line.push(move)
    return " ".join(sans)
