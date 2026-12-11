"""A training game against the human-like engine, with coaching built in.

Coaching while playing:
* **blunder check** — a move that would be a mistake or blunder is held back with a
  warning; the player can look again or play it anyway;
* **hint** — the engine's move and line, on request (counted in the summary);
* **think-time discipline** — time per move is measured; the page warns past a limit.

After the game: per-move judgements, Lichess game accuracy for both sides, the
mistakes with their tags, a PGN in ``data/play/`` and a session in coaching memory.
Games can start from the normal position or from a position the player got wrong in a
real game (``training_positions``), which is the most targeted practice there is.
"""

from __future__ import annotations

import contextlib
import io
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn

from chesscoach.coach.memory import CoachMemory, SessionRecord
from chesscoach.config import ClassificationConfig, Config
from chesscoach.engine.runner import resolve_engine
from chesscoach.engine.scores import Eval, clamped_cp, game_accuracy
from chesscoach.play.core import (
    Judgement,
    Line,
    Style,
    analyse,
    choose_move,
    judge,
    move_class,
    phase_of,
    position_eval,
)
from chesscoach.play.explain import Coaching, Explainer

log = logging.getLogger(__name__)

NODES = 250_000  # per analysis; ~0.1-0.3 s with several threads
CLASSIFY = ClassificationConfig()
THREADS = 4


STOCKFISH_ELO = (1320, 3190)  # Stockfish's UCI_Elo range
STOCKFISH_MOVE_S = 0.5


@dataclass(frozen=True)
class PlaySettings:
    rating: int = 1000
    my_color: chess.Color = chess.WHITE
    blunder_check: bool = True
    think_limit_s: float | None = None  # warn when a move takes longer
    start_fen: str | None = None
    source_game: str | None = None  # when replaying a position from a real game
    seed: int | None = None
    # Who picks the engine's moves: 'mine' (the player's real opponents' style),
    # 'lichess' (Lichess players' style, Lichess ratings) or 'stockfish' (UCI_Elo).
    opponent: str = "mine"

    @property
    def opponent_label(self) -> str:
        if self.opponent == "stockfish":
            return f"Stockfish limited to {self.rating} Elo"
        if self.opponent == "lichess":
            return f"an engine playing like Lichess {self.rating}–{self.rating + 99} players"
        return f"an engine playing like ~{self.rating}"


@dataclass
class MoveRecord:
    ply: int
    by: str  # 'me' | 'engine'
    san: str
    uci: str
    classification: str
    win_loss: float
    white_cp_after: int  # for game accuracy (mates clamped to ±1000)
    tags: list[str] = field(default_factory=list)
    best_san: str = ""
    best_line: str = ""
    spent_s: float | None = None
    hinted: bool = False
    warned: bool = False  # blunder check fired and the player played it anyway
    coaching: Coaching | None = None  # the coach's words on this move (player's only)


def open_play_engine(cfg: Config) -> chess.engine.SimpleEngine:
    engine = chess.engine.SimpleEngine.popen_uci(resolve_engine(cfg.engine.path))
    engine.configure({"Threads": THREADS, "Hash": cfg.engine.hash_mb})
    return engine


def open_limited_engine(cfg: Config, elo: int) -> chess.engine.SimpleEngine:
    """Stockfish with its own strength limit: weakened by design, not human-like."""
    low, high = STOCKFISH_ELO
    engine = chess.engine.SimpleEngine.popen_uci(resolve_engine(cfg.engine.path))
    engine.configure({"Threads": 1, "UCI_LimitStrength": True, "UCI_Elo": max(low, min(high, elo))})
    return engine


class GameSession:
    def __init__(
        self,
        cfg: Config,
        settings: PlaySettings,
        style: Style,
        engine: chess.engine.SimpleEngine | None = None,
        book: Callable[[chess.Board], list[tuple[chess.Move, int]]] | None = None,
        explainer: Explainer | None = None,
    ) -> None:
        self.cfg, self.settings, self.style = cfg, settings, style
        self.book = book
        self.explainer = explainer  # coaching on each of the player's moves
        self.engine = engine or open_play_engine(cfg)
        # In Stockfish mode a second, strength-limited engine picks the moves; the full
        # engine still judges them for the review.
        self.limited: chess.engine.SimpleEngine | None = None
        if settings.opponent == "stockfish":
            self.limited = open_limited_engine(cfg, settings.rating)
        self.board = chess.Board(settings.start_fen) if settings.start_fen else chess.Board()
        self.start_fen = self.board.fen()
        self.rng = random.Random(settings.seed)
        self.records: list[MoveRecord] = []
        self.pending: Judgement | None = None  # held back by the blunder check
        self.hints = 0
        self.book_moves = 0  # engine moves taken from the player's real opponents
        self.resigned = False
        # Goes up on every change, including a move that was refused: the page keys the
        # board on it, so a move is never mistaken for one it already handled.
        self.version = 0
        self.started_at = datetime.now()
        self._turn_started = time.monotonic()
        self._hint_used = False
        self._lines: list[Line] | None = None  # analysis of the current position
        if not self.my_turn and not self.over:
            self.engine_move()

    # --- state ---------------------------------------------------------------------------

    @property
    def my_turn(self) -> bool:
        return self.board.turn == self.settings.my_color and not self.over

    @property
    def over(self) -> bool:
        return self.resigned or self.board.is_game_over(claim_draw=True)

    @property
    def result(self) -> str:
        if self.resigned:
            return "0-1" if self.settings.my_color == chess.WHITE else "1-0"
        return self.board.result(claim_draw=True)

    @property
    def my_score(self) -> float | None:
        if not self.over:
            return None
        res = self.result
        if res == "1/2-1/2":
            return 0.5
        return 1.0 if (res == "1-0") == (self.settings.my_color == chess.WHITE) else 0.0

    def elapsed(self) -> float:
        return time.monotonic() - self._turn_started

    # --- the player's moves -----------------------------------------------------------------

    def try_move(self, uci: str, *, confirm: bool = False) -> Judgement | None:
        """Judge and (unless held back) play the player's move, then the engine's reply.

        Returns the judgement; ``self.pending`` is set instead of playing when the blunder
        check holds the move back. Returns None for an illegal move or not my turn.
        """
        self.version += 1
        if not self.my_turn:
            return None
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return None
        if move not in self.board.legal_moves:
            # Promotions arrive without a piece from a plain click: default to a queen.
            move = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)
            if move not in self.board.legal_moves:
                return None
        spent = self.elapsed()
        judgement = self._judge(move)
        if self.settings.blunder_check and judgement.is_error and not confirm:
            self.pending = judgement
            return judgement
        warned = self.pending is not None and self.pending.move == move
        self.pending = None
        coaching = self.explainer.explain(self.board, judgement) if self.explainer else None
        self._push(
            move,
            by="me",
            classification=judgement.classification,
            win_loss=judgement.win_loss,
            white_cp=self._white_cp_after_my_move(),
            tags=judgement.tags,
            best_san=judgement.best_san,
            best_line=judgement.best_line_san,
            spent=spent,
            warned=warned,
            coaching=coaching,
        )
        if not self.over:
            self.engine_move()
        return judgement

    def cancel_pending(self) -> None:
        self.pending = None
        self.version += 1

    def hint(self) -> Line | None:
        if not self.my_turn:
            return None
        lines = self._current_lines()
        if not self._hint_used:
            self.hints += 1
            self._hint_used = True
        return lines[0] if lines else None

    def take_back(self) -> bool:
        """Undo the engine's reply and the player's last move (training, not a game)."""
        if len(self.records) < 2 or self.records[-1].by != "engine":
            return False
        for _ in range(2):
            self.board.pop()
            self.records.pop()
        self._new_turn()
        return True

    def resign(self) -> None:
        self.resigned = True
        self.version += 1

    # --- the engine ------------------------------------------------------------------------

    def engine_move(self) -> chess.Move:
        lines = analyse(
            self.engine, self.board, nodes=NODES, multipv=self.board.legal_moves.count()
        )
        known = self.book(self.board) if self.book is not None else []
        if self.limited is not None:
            known = []
            move = self._limited_move() or lines[0].move
        elif known:
            move = self.rng.choices([m for m, _ in known], weights=[n for _, n in known])[0]
        else:
            move, _ = choose_move(lines, phase_of(self.board), self.style, self.rng)
        chosen = next(line for line in lines if line.move == move)
        cls_ = move_class(max(0.0, lines[0].win - chosen.win), move == lines[0].move, CLASSIFY)
        self.book_moves += bool(known)
        loss = max(0.0, lines[0].win - chosen.win)
        cp = clamped_cp(chosen.eval)  # engine's POV
        white_cp = cp if self.board.turn == chess.WHITE else -cp
        self._push(move, by="engine", classification=cls_, win_loss=loss, white_cp=white_cp)
        return move

    # --- after the game --------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        mine = [r for r in self.records if r.by == "me"]
        start_white_first = chess.Board(self.start_fen).turn == chess.WHITE
        white_cps = [r.white_cp_after for r in self.records]
        acc_white, acc_black = (None, None)
        if start_white_first and white_cps:
            acc_white, acc_black = game_accuracy(white_cps)
        me_white = self.settings.my_color == chess.WHITE
        counts = {c: sum(r.classification == c for r in mine) for c in ("mistake", "blunder")}
        return {
            "result": self.result,
            "my_score": self.my_score,
            "moves": len(mine),
            "my_accuracy": acc_white if me_white else acc_black,
            "engine_accuracy": acc_black if me_white else acc_white,
            "mistakes": counts["mistake"],
            "blunders": counts["blunder"],
            "warnings_overridden": sum(r.warned for r in mine),
            "hints": self.hints,
            "avg_think_s": (sum(r.spent_s or 0 for r in mine) / len(mine) if mine else None),
            "errors": [
                {
                    "ply": r.ply,
                    "move": r.san,
                    "class": r.classification,
                    "win_loss": round(r.win_loss, 1),
                    "tags": r.tags,
                    "best": r.best_san,
                    "line": r.best_line,
                    "why": r.coaching.why if r.coaching else "",
                    "coaching": r.coaching,
                }
                for r in mine
                if r.classification in ("mistake", "blunder")
            ],
        }

    def pgn(self) -> str:
        game = chess.pgn.Game()
        me, bot = "You", f"ChessCoach ({self.settings.opponent_label})"
        game.headers.update(
            {
                "Event": "ChessCoach training game",
                "Date": self.started_at.strftime("%Y.%m.%d"),
                "White": me if self.settings.my_color == chess.WHITE else bot,
                "Black": bot if self.settings.my_color == chess.WHITE else me,
                "Result": self.result if self.over else "*",
            }
        )
        if self.start_fen != chess.STARTING_FEN:
            game.setup(chess.Board(self.start_fen))
        node: chess.pgn.GameNode = game
        for record, move in zip(self.records, self.board.move_stack, strict=True):
            child = node.add_variation(move)
            if record.by == "me" and record.classification in ("inaccuracy", "mistake", "blunder"):
                note = f"{record.classification}; best {record.best_san}"
                if record.coaching:
                    note += f". {record.coaching.as_text()}"
                child.comments = [note]
            node = child
        out = io.StringIO()
        print(game, file=out, end="\n")
        return out.getvalue()

    def save(self) -> Path:
        """Store the PGN and a coaching-memory session; returns the PGN path."""
        folder = self.cfg.paths.data_dir / "play"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.started_at:%Y%m%d-%H%M%S}.pgn"
        path.write_text(self.pgn(), encoding="utf-8")
        s = self.summary()
        colour = "White" if self.settings.my_color == chess.WHITE else "Black"
        lines = [
            f"Result {s['result']}; my accuracy "
            + (f"{s['my_accuracy']:.1f}" if s["my_accuracy"] is not None else "n/a"),
            f"{s['mistakes']} mistakes, {s['blunders']} blunders, {s['hints']} hints, "
            f"{s['warnings_overridden']} blunder warnings ignored",
            *[
                f"- {e['move']} ({e['class']}, -{e['win_loss']}%, {', '.join(e['tags'])}); "
                f"better {e['best']}. {e['why']}"
                for e in s["errors"]
            ],
            f"PGN: {path}",
        ]
        CoachMemory(self.cfg.paths.coach_db_path).save_session(
            SessionRecord(
                session_id=f"play-{self.started_at:%Y%m%d%H%M%S}",
                kind="play",
                question=_describe(self.settings, colour),
                answer="\n".join(lines),
                model="stockfish",
                tool_calls=0,
                input_tokens=0,
                output_tokens=0,
            )
        )
        return path

    def close(self) -> None:
        for engine in (self.engine, self.limited):
            if engine is not None:
                with contextlib.suppress(chess.engine.EngineError, OSError):
                    engine.quit()

    # --- internals -------------------------------------------------------------------------

    def _limited_move(self) -> chess.Move | None:
        assert self.limited is not None
        result = self.limited.play(self.board, chess.engine.Limit(time=STOCKFISH_MOVE_S))
        return result.move

    def _current_lines(self) -> list[Line]:
        if self._lines is None:
            self._lines = analyse(self.engine, self.board, nodes=NODES, multipv=3)
        return self._lines

    def _judge(self, move: chess.Move) -> Judgement:
        before = self._current_lines()
        after_board = self.board.copy()
        after_board.push(move)
        self._after = position_eval(self.engine, after_board, NODES)
        return judge(self.board, move, before, self._after)

    def _white_cp_after_my_move(self) -> int:
        after = getattr(self, "_after", None)
        ev = after.eval if after is not None else Eval(cp=0)
        cp = clamped_cp(ev)  # POV of the side to move after my move, i.e. the engine
        return -cp if self.settings.my_color == chess.WHITE else cp

    def _push(
        self,
        move: chess.Move,
        *,
        by: str,
        classification: str,
        win_loss: float,
        white_cp: int,
        tags: list[str] | None = None,
        best_san: str = "",
        best_line: str = "",
        spent: float | None = None,
        warned: bool = False,
        coaching: Coaching | None = None,
    ) -> None:
        san = self.board.san(move)
        self.board.push(move)
        self.records.append(
            MoveRecord(
                ply=len(self.records) + 1,
                by=by,
                san=san,
                uci=move.uci(),
                classification=classification,
                win_loss=win_loss,
                white_cp_after=white_cp,
                tags=tags or [],
                best_san=best_san,
                best_line=best_line,
                spent_s=spent,
                hinted=by == "me" and self._hint_used,
                warned=warned,
                coaching=coaching,
            )
        )
        self._new_turn()

    def _new_turn(self) -> None:
        self.version += 1
        self._lines = None
        self._hint_used = False
        self._turn_started = time.monotonic()


def _describe(settings: PlaySettings, colour: str) -> str:
    text = f"Training game as {colour} vs {settings.opponent_label}"
    return f"{text} (from game {settings.source_game})" if settings.source_game else text
