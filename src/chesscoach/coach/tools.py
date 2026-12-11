"""The coach's tools: everything Claude may look up, and nothing it may change.

Each tool answers from the local data — the DuckDB database (opened read-only),
the engine, and the coaching memory — and returns compact JSON. The coach is told
to back every claim about the player with a tool result, so these tools *are* its
evidence. Two write paths exist and both only touch coaching memory: saving a
training recommendation and updating its status.

Inputs are validated here, not trusted: a bad input becomes an error result that
Claude can read and correct (see ``ToolInputError``).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import chess
import duckdb
import pandas as pd

from chesscoach.coach.memory import FOCUS_AREAS, STATUSES, CoachMemory
from chesscoach.config import Config
from chesscoach.db import connect
from chesscoach.engine.runner import EngineSpec, evaluate, open_engine, resolve_engine
from chesscoach.knowledge.index import KnowledgeBase, KnowledgeError, kb_path
from chesscoach.patterns.tags import TAGS, VALUES
from chesscoach.stats import explore, profile, queries
from chesscoach.stats.filters import GameFilter

MAX_ROWS = 60  # rows of any table returned to the model
SQL_MAX_ROWS = 200
TIME_CLASSES = ("bullet", "blitz", "rapid", "daily")
PHASES = ("opening", "middlegame", "endgame")


class ToolInputError(ValueError):
    """The model sent an input the tool cannot use; reported back as an error result."""


# --- schemas -------------------------------------------------------------------------

_FILTERS: dict[str, Any] = {
    "time_classes": {
        "type": "array",
        "items": {"type": "string", "enum": list(TIME_CLASSES)},
        "description": "Restrict to these time controls. Omit for all.",
    },
    "since": {"type": "string", "description": "Games ending on/after this date, YYYY-MM-DD."},
    "until": {"type": "string", "description": "Games ending on/before this date, YYYY-MM-DD."},
    "color": {"type": "string", "enum": ["white", "black"], "description": "My colour."},
}


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "get_overview",
        "description": (
            "Headline results and engine accuracy: games, W/D/L, score vs. Elo expectation, "
            "current ratings, Lichess game accuracy and errors per game for me vs. my "
            "opponents, by time control. Start most questions here."
        ),
        "input_schema": _schema(dict(_FILTERS)),
    },
    {
        "name": "get_weaknesses",
        "description": (
            "Mistake patterns (board-based tags on my mistakes and blunders) ranked by win% "
            "lost per game, with my rate vs. my opponents' and how many losses each decided; "
            "error rates by game phase; how often winning positions are converted and losing "
            "ones saved. Use for 'what are my weaknesses' questions."
        ),
        "input_schema": _schema(dict(_FILTERS)),
    },
    {
        "name": "get_time_management",
        "description": (
            "Clock use: how often each side falls under 10% of base time and the score when "
            "it happens, games lost/won on time, error rates by clock left and by thinking time."
        ),
        "input_schema": _schema(dict(_FILTERS)),
    },
    {
        "name": "get_openings",
        "description": (
            "Per opening family and colour: games, score vs. expected, my win% after move 10 "
            "(how the opening went) and my accuracy in moves 1-10. Pass `family` to get its "
            "named variations instead."
        ),
        "input_schema": _schema(
            {
                **_FILTERS,
                "min_games": {"type": "integer", "description": "Default 30 (5 for variations)."},
                "family": {"type": "string", "description": "Exact opening family name."},
            }
        ),
    },
    {
        "name": "get_opponents",
        "description": (
            "Results by opponent rating band and by rating gap, with Elo expectation and "
            "both sides' accuracy."
        ),
        "input_schema": _schema(dict(_FILTERS)),
    },
    {
        "name": "get_progress",
        "description": (
            "Improvement over time: my last N analysed games vs. the N before them (score, "
            "accuracy, blunders, time trouble), monthly accuracy vs. opponents, monthly score."
        ),
        "input_schema": _schema(
            {**_FILTERS, "last_n": {"type": "integer", "description": "Default 20."}}
        ),
    },
    {
        "name": "list_games",
        "description": (
            "Recent games, newest first: id, date, time control, colour, opponent and "
            "ratings, result, opening, accuracies, blunders. `search` matches opponent or "
            "opening name."
        ),
        "input_schema": _schema(
            {
                **_FILTERS,
                "search": {"type": "string"},
                "outcome": {"type": "string", "enum": ["win", "draw", "loss"]},
                "limit": {"type": "integer", "description": "Default 20, max 50."},
            }
        ),
    },
    {
        "name": "get_game",
        "description": (
            "One game move by move: every move with the mover, clock, engine class and "
            "win% before/after (mover's view); for each inaccuracy or worse also the "
            "position (FEN) before it, the engine's line and the mistake tags. "
            "`game_id` may be 'latest'."
        ),
        "input_schema": _schema({"game_id": {"type": "string"}}, ["game_id"]),
    },
    {
        "name": "get_pattern_examples",
        "description": (
            "Recent examples of one mistake pattern from my games, with the position before "
            "the move, what I played and the engine's line."
        ),
        "input_schema": _schema(
            {
                **_FILTERS,
                "tag": {"type": "string", "enum": list(TAGS)},
                "limit": {"type": "integer", "description": "Default 8, max 20."},
            },
            ["tag"],
        ),
    },
    {
        "name": "get_training_positions",
        "description": (
            "Puzzles from my own games: positions where I went wrong and one move clearly "
            "stood out. Returns the FEN (side to move = me), what I played and the engine "
            "solution line. Use to build exercises."
        ),
        "input_schema": _schema(
            {
                **_FILTERS,
                "tag": {"type": "string", "enum": list(TAGS)},
                "phase": {"type": "string", "enum": list(PHASES)},
                "limit": {"type": "integer", "description": "Default 8, max 20."},
            }
        ),
    },
    {
        "name": "analyze_position",
        "description": (
            "Run Stockfish on a position (FEN or EPD) and describe the board: the top lines "
            "in SAN with evaluations from the side to move's view, material, pieces that are "
            "attacked and insufficiently defended, checks. Use it before explaining any "
            "variation that is not already in a tool result."
        ),
        "input_schema": _schema(
            {
                "fen": {"type": "string"},
                "lines": {"type": "integer", "description": "Number of lines, 1-3. Default 3."},
            },
            ["fen"],
        ),
    },
    {
        "name": "run_sql",
        "description": (
            "Read-only DuckDB SQL for questions the other tools do not cover. One SELECT or "
            "WITH statement; at most 200 rows are returned. Tables/views: game_facts (one row "
            "per game: game_id, end_time, time_class, rated, is_standard, my_color, opponent, "
            "my_pre_elo, opp_pre_elo, rating_diff, expected_score, my_outcome, my_score, "
            "end_reason, opening_family, opening_name, eco, move_count, base_s, inc_s, month), "
            "game_accuracy (game_id, my_accuracy, opp_accuracy, my_acpl, opp_acpl), "
            "move_facts (one row per analysed move: game_id, ply, color, is_mine, san, phase, "
            "classification, win_before, win_after, win_loss, cp_loss, accuracy, best_move, "
            "best_line, missed_mate, best_margin, clock_s, time_spent_s, clock_before_s, "
            "clock_share, piece, is_capture, is_check, tags, primary_tag), critical_moments. "
            "Always filter game_facts with is_standard AND my_outcome <> 'aborted'."
        ),
        "input_schema": _schema({"sql": {"type": "string"}}, ["sql"]),
    },
    {
        "name": "search_knowledge",
        "description": (
            "Search the chess knowledge base: Capablanca's 'Chess Fundamentals' (1921), "
            "Staunton's 'Blue Book of Chess' (1910) and Wikipedia chess articles. Returns "
            "passages verbatim with source, author, year, location and licence. Keyword "
            "query; the old books use descriptive notation (P-K4) and older spelling "
            "(Kt = knight). Only these passages may be quoted or attributed to a source."
        ),
        "input_schema": _schema(
            {
                "query": {"type": "string"},
                "source_id": {
                    "type": "string",
                    "enum": ["capablanca-fundamentals", "staunton-blue-book", "wikipedia"],
                },
                "limit": {"type": "integer", "description": "Default 5, max 10."},
            },
            ["query"],
        ),
    },
    {
        "name": "get_opening_reference",
        "description": (
            "Named opening lines from the Lichess opening list (ECO code, name, moves in "
            "SAN). Query by name words ('Scotch Classical') or ECO code ('C45')."
        ),
        "input_schema": _schema(
            {
                "query": {"type": "string"},
                "limit": {"type": "integer", "description": "Default 15, max 40."},
            },
            ["query"],
        ),
    },
    {
        "name": "verify_quote",
        "description": (
            "Check that a quotation appears verbatim in the knowledge base (case, quote "
            "marks and spacing ignored; '...' may elide words). Returns the passages that "
            "contain it, or none. Call it before quoting a source."
        ),
        "input_schema": _schema({"quote": {"type": "string"}}, ["quote"]),
    },
    {
        "name": "get_report",
        "description": (
            "The period report: results and rating change, engine measures and mistake "
            "patterns tested against the 90 days before (emerging weaknesses / improvements), "
            "openings, progress on saved recommendations, and puzzles from that period."
        ),
        "input_schema": _schema(
            {
                "period": {
                    "type": "string",
                    "description": "week (default), last-week, month, last-month or YYYY-MM.",
                }
            }
        ),
    },
    {
        "name": "get_coaching_history",
        "description": (
            "My previous coaching sessions (questions and your answers, newest first) and the "
            "training recommendations you made, with their status. Check this before giving "
            "a training plan, so you follow up rather than repeat."
        ),
        "input_schema": _schema(
            {"limit": {"type": "integer", "description": "Sessions to return. Default 5."}}
        ),
    },
    {
        "name": "save_recommendation",
        "description": (
            "Store one concrete training recommendation in coaching memory, with the evidence "
            "(numbers from tool results) it is based on, so later sessions can check on it."
        ),
        "input_schema": _schema(
            {
                "focus_area": {"type": "string", "enum": list(FOCUS_AREAS)},
                "title": {"type": "string"},
                "details": {"type": "string"},
                "evidence": {"type": "string"},
            },
            ["focus_area", "title", "details", "evidence"],
        ),
    },
    {
        "name": "update_recommendation",
        "description": "Mark a stored recommendation done or dropped (or open again).",
        "input_schema": _schema(
            {
                "rec_id": {"type": "string"},
                "status": {"type": "string", "enum": list(STATUSES)},
            },
            ["rec_id", "status"],
        ),
    },
]


def api_tools(eager_input_streaming: bool = True) -> list[dict[str, Any]]:
    """Tool definitions for the Messages API (deterministic order, for prompt caching)."""
    if not eager_input_streaming:
        return [dict(spec) for spec in TOOL_SPECS]
    return [{**spec, "eager_input_streaming": True} for spec in TOOL_SPECS]


# --- execution -----------------------------------------------------------------------


@dataclass
class ToolBox:
    cfg: Config
    memory: CoachMemory
    session_id: str | None = None

    def run(self, name: str, raw: Any) -> str:
        """Execute a tool and return its JSON result. Raises ToolInputError on bad input."""
        handler = _HANDLERS.get(name)
        if handler is None:
            raise ToolInputError(f"unknown tool {name!r}")
        if not isinstance(raw, dict):
            raise ToolInputError("tool input must be a JSON object")
        spec = next(s for s in TOOL_SPECS if s["name"] == name)
        allowed = set(spec["input_schema"]["properties"])
        extra = set(raw) - allowed
        if extra:
            raise ToolInputError(f"unknown argument(s): {', '.join(sorted(extra))}")
        missing = [k for k in spec["input_schema"]["required"] if k not in raw]
        if missing:
            raise ToolInputError(f"missing argument(s): {', '.join(missing)}")
        return _dumps(handler(self, raw))

    def query(self, fn: Callable[..., Any], *args: Any) -> Any:
        with connect(self.cfg.paths.db_path, read_only=True) as con:
            return fn(con, *args)


def _overview(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    f = _filter(a)
    return {
        "results": box.query(queries.summary, f),
        "current_ratings": _records(box.query(queries.current_ratings, f)),
        "accuracy_by_time_control": _records(box.query(profile.accuracy_summary, f)),
        "notes": "Accuracy = Lichess game accuracy (0-100). Score: draw = 0.5.",
    }


def _weaknesses(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    f = _filter(a)
    return {
        "patterns": _records(box.query(profile.weaknesses, f)),
        "pattern_definitions": TAGS,
        "errors_by_phase": _records(box.query(profile.errors_by_phase, f)),
        "conversion": _records(box.query(profile.conversion, f)),
        "notes": (
            "patterns: per_100_games = how often (me), opp_per_100_games = opponents, "
            "vs_opponents = ratio (>1 worse than peers), win_pct_per_game = average win% "
            "lost per game to this pattern, decided_losses = lost games whose worst move "
            "had this tag. 'was winning' = reached >= 80% win chance; score from that side."
        ),
    }


def _time(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    f = _filter(a)
    return {
        "time_trouble": _records(box.query(profile.time_trouble, f)),
        "errors_by_clock_left": _records(box.query(profile.errors_by_clock, f)),
        "errors_by_thinking_time": _records(box.query(profile.errors_by_think_time, f)),
        "notes": (
            "Time trouble = under 10% of base time at some point. Thinking-time rows exclude "
            "time trouble and the opening; they are correlational (hard positions take longer)."
        ),
    }


def _openings(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    f = _filter(a)
    family = a.get("family")
    if family is not None:
        family = _text(family, "family")
        lines = box.query(profile.opening_lines, f, family, _int(a, "min_games", 5, 1, 1000))
        return {"family": family, "variations": _records(lines)}
    df = box.query(profile.opening_outcomes, f, _int(a, "min_games", 30, 1, 1000))
    return {
        "openings": _records(df),
        "notes": (
            "win_pct_after_10 is my engine win chance after move 10; as Black 45-48% is "
            "normal. score - expected separates results from the rating gap."
        ),
    }


def _opponents(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    f = _filter(a)
    return {
        "by_rating_band": _records(box.query(profile.opponent_bands, f, 100)),
        "by_rating_gap": _records(box.query(queries.results_by, f, "rating_diff", 10)),
        "notes": "rating_gap key = opponent minus me, 10-point buckets (lower bound).",
    }


def _progress(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    f = _filter(a)
    n = _int(a, "last_n", 20, 5, 1000)
    return {
        "recent_vs_previous": _records(box.query(profile.recent_vs_previous, f, n)),
        "monthly_accuracy": _records(box.query(profile.accuracy_trend, f, 20)),
        "monthly_results": _records(box.query(queries.results_by, f, "month", 20)),
    }


def _list_games(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    f = _filter(a)
    outcome = a.get("outcome")
    outcomes = (_enum(outcome, explore.OUTCOMES, "outcome"),) if outcome else explore.OUTCOMES
    search = _text(a.get("search", ""), "search", allow_empty=True)
    df = box.query(explore.game_list, f, search, outcomes, False, _int(a, "limit", 20, 1, 50))
    return {"games": _records(df.drop(columns=["url"]))}


def _game(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    game_id = _text(a["game_id"], "game_id")
    if game_id == "latest":
        latest = box.query(explore.game_list, GameFilter(), "", explore.OUTCOMES, True, 1)
        if not len(latest):
            raise ToolInputError("no analysed games yet")
        game_id = str(latest.iloc[0]["game_id"])
    header = box.query(explore.game_header, game_id)
    if header is None:
        raise ToolInputError(f"no game with id {game_id!r}; use list_games to find ids")
    moves = box.query(explore.game_moves, game_id)
    keep = [
        "game_id", "end_time", "time_class", "time_control", "rated", "my_color", "opponent",
        "my_pre_elo", "opp_pre_elo", "my_outcome", "end_reason", "opening_name", "eco",
        "move_count", "my_accuracy", "opp_accuracy", "my_acpl", "opp_acpl", "url",
    ]  # fmt: skip
    rows = []
    for m in moves.to_dict("records"):
        row: dict[str, Any] = {
            "ply": m["ply"],
            "move": f"{m['move_number']}{'.' if m['color'] == 'white' else '...'} {m['san']}",
            "by": "me" if m["is_mine"] else "opponent",
            "clock_s": m["clock_s"],
            "spent_s": m["time_spent_s"],
        }
        if isinstance(m["classification"], str):
            row.update(
                cls=m["classification"],
                win=f"{m['win_before']:.0f}->{m['win_after']:.0f}",
            )
            if m["classification"] in ("inaccuracy", "mistake", "blunder") or m["missed_mate"]:
                row.update(
                    fen_before=m["epd_before"],
                    engine_line=m["best_line"],
                    tags=list(m["tags"]) if _is_list(m["tags"]) else [],
                    missed_mate=bool(m["missed_mate"]),
                )
        rows.append(row)
    return {
        "game": {k: header.get(k) for k in keep},
        "moves": rows,
        "notes": (
            "win = mover's win% before->after the move. Engine lines are Stockfish, "
            "from the position before the move. Moves have no cls if not analysed."
        ),
    }


def _examples(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    tag = _enum(a["tag"], tuple(TAGS), "tag")
    df = box.query(explore.tag_examples, _filter(a), tag, _int(a, "limit", 8, 1, 20))
    return {"tag": tag, "definition": TAGS[tag], "examples": _records(df.drop(columns=["url"]))}


def _training(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    tag = _enum(a["tag"], tuple(TAGS), "tag") if a.get("tag") else None
    phase = _enum(a["phase"], PHASES, "phase") if a.get("phase") else None
    df = box.query(explore.training_positions, _filter(a), tag, phase, _int(a, "limit", 8, 1, 20))
    return {
        "positions": _records(df.drop(columns=["url"])),
        "notes": "epd = position before my move; side_to_move = me. solution = engine line.",
    }


def _analyze(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    fen = _text(a["fen"], "fen")
    try:
        board = chess.Board(fen) if len(fen.split()) >= 6 else chess.Board.from_epd(fen)[0]
    except ValueError as exc:
        raise ToolInputError(f"invalid FEN: {exc}") from exc
    if not board.is_valid():
        raise ToolInputError("illegal position")
    lines = _int(a, "lines", 3, 1, 3)
    spec = EngineSpec(
        resolve_engine(box.cfg.engine.path),
        box.cfg.engine.deep_nodes,
        lines,
        box.cfg.engine.hash_mb,
    )
    with open_engine(spec) as engine:
        results = evaluate(engine, board.epd(), spec.nodes, lines)
    return {
        "side_to_move": "white" if board.turn else "black",
        "board": board_facts(board),
        "lines": [
            {
                "rank": r[0],
                "eval": _score_text(r[2], r[3]),
                "line": r[8],
                "depth": r[4],
            }
            for r in results
        ],
        "notes": f"Stockfish, {spec.nodes:,} nodes; evals from the side to move's view.",
    }


def _kb(box: ToolBox) -> KnowledgeBase:
    try:
        return KnowledgeBase(kb_path(box.cfg))
    except KnowledgeError as exc:
        raise ToolInputError(str(exc)) from exc


def _search_kb(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    source = a.get("source_id")
    if source is not None:
        source = _text(source, "source_id")
    hits = _kb(box).search(
        _text(a["query"], "query"), source_id=source, limit=_int(a, "limit", 5, 1, 10)
    )
    for h in hits:
        h.pop("score", None)
        h["cite_as"] = _citation(h)
    return {
        "passages": hits,
        "notes": (
            "Quote only text that appears in a passage, verbatim, and cite it with cite_as. "
            "Old books: descriptive notation (P-K4 = e4 for White), Kt = knight."
        ),
    }


def _openings_ref(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    lines = _kb(box).openings(_text(a["query"], "query"), _int(a, "limit", 15, 1, 40))
    return {"lines": lines, "source": "Lichess chess-openings (CC0)"}


def _verify(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    hits = _kb(box).verify_quote(_text(a["quote"], "quote"))
    for h in hits:
        h["cite_as"] = _citation(h)
    return {"verified": bool(hits), "found_in": hits}


def _citation(h: dict[str, Any]) -> str:
    if h["source_id"] == "wikipedia":
        return f'Wikipedia, "{h["location"]}" ({h["doc_url"]}), CC BY-SA 4.0'
    return f"{h['author']}, {h['source_title']} ({h['year']}), {h['location']}"


_SQL_START = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


def _sql(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    sql = _text(a["sql"], "sql").strip().rstrip(";")
    if not _SQL_START.match(sql) or ";" in sql:
        raise ToolInputError("only a single SELECT or WITH statement is allowed")
    with connect(box.cfg.paths.db_path, read_only=True) as con:
        # No files, network or extensions from model-written SQL; cannot be re-enabled.
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        try:
            cur = con.execute(sql)
            columns = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(SQL_MAX_ROWS + 1)
        except duckdb.Error as exc:
            raise ToolInputError(f"SQL error: {exc}") from exc
    df = pd.DataFrame(rows, columns=columns)
    truncated = len(df) > SQL_MAX_ROWS
    return {"rows": _records(df.head(SQL_MAX_ROWS), SQL_MAX_ROWS), "truncated": truncated}


def _report(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    from chesscoach.reports.build import build_report
    from chesscoach.stats.trends import month_of, week_of

    period = _text(a.get("period") or "week", "period")
    today = date.today()
    if period == "week":
        chosen = week_of(today)
    elif period == "last-week":
        chosen = week_of(week_of(today).start - timedelta(days=1))
    elif period == "month":
        chosen = month_of(today)
    elif period == "last-month":
        chosen = month_of(month_of(today).start - timedelta(days=1))
    elif re.fullmatch(r"\d{4}-\d{2}", period):
        chosen = month_of(date.fromisoformat(f"{period}-01"))
    else:
        raise ToolInputError("period must be week, last-week, month, last-month or YYYY-MM")
    report = build_report(box.cfg, chosen)
    return {"period": chosen.label, "markdown": report.markdown}


def _history(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    sessions = box.memory.recent_sessions(_int(a, "limit", 5, 1, 30))
    for s in sessions:
        s["answer"] = _clip(str(s["answer"]), 1500)
    return {"sessions": sessions, "recommendations": box.memory.recommendations()}


def _save_rec(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    rec_id = box.memory.add_recommendation(
        focus_area=_enum(a["focus_area"], FOCUS_AREAS, "focus_area"),
        title=_text(a["title"], "title"),
        details=_text(a["details"], "details"),
        evidence=_text(a["evidence"], "evidence"),
        session_id=box.session_id,
    )
    return {"saved": rec_id}


def _update_rec(box: ToolBox, a: dict[str, Any]) -> dict[str, Any]:
    status = _enum(a["status"], STATUSES, "status")
    if not box.memory.set_status(_text(a["rec_id"], "rec_id"), status):
        raise ToolInputError("no recommendation with that rec_id")
    return {"updated": a["rec_id"], "status": status}


_HANDLERS: dict[str, Callable[[ToolBox, dict[str, Any]], dict[str, Any]]] = {
    "get_overview": _overview,
    "get_weaknesses": _weaknesses,
    "get_time_management": _time,
    "get_openings": _openings,
    "get_opponents": _opponents,
    "get_progress": _progress,
    "list_games": _list_games,
    "get_game": _game,
    "get_pattern_examples": _examples,
    "get_training_positions": _training,
    "analyze_position": _analyze,
    "run_sql": _sql,
    "search_knowledge": _search_kb,
    "get_opening_reference": _openings_ref,
    "verify_quote": _verify,
    "get_report": _report,
    "get_coaching_history": _history,
    "save_recommendation": _save_rec,
    "update_recommendation": _update_rec,
}
assert set(_HANDLERS) == {s["name"] for s in TOOL_SPECS}


# --- board description -----------------------------------------------------------------


def board_facts(board: chess.Board) -> dict[str, Any]:
    """What a coach would note at a glance, computed rather than imagined."""
    material = {
        "white": sum(VALUES[p.piece_type] for p in board.piece_map().values() if p.color),
        "black": sum(VALUES[p.piece_type] for p in board.piece_map().values() if not p.color),
    }
    return {
        "ascii": str(board),
        "material": material,
        "in_check": board.is_check(),
        "legal_moves": board.legal_moves.count(),
        "loose_pieces": {
            "white": _loose(board, chess.WHITE),
            "black": _loose(board, chess.BLACK),
        },
    }


def _loose(board: chess.Board, color: chess.Color) -> list[str]:
    """Pieces (not pawns/king) attacked and undefended, or attacked by a cheaper piece."""
    out = []
    for square, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type in (chess.PAWN, chess.KING):
            continue
        attackers = board.attackers(not color, square)
        if not attackers:
            continue
        value = VALUES[piece.piece_type]
        cheapest = min(VALUES[board.piece_type_at(s) or chess.KING] or 99 for s in attackers)
        if not board.is_attacked_by(color, square) or cheapest < value:
            out.append(f"{piece.symbol()}{chess.square_name(square)}")
    return out


# --- helpers -------------------------------------------------------------------------


def _filter(a: dict[str, Any]) -> GameFilter:
    classes = a.get("time_classes") or []
    if not isinstance(classes, list):
        raise ToolInputError("time_classes must be a list")
    color = a.get("color")
    return GameFilter(
        start=_date(a.get("since"), "since"),
        end=_date(a.get("until"), "until"),
        time_classes=tuple(_enum(c, TIME_CLASSES, "time_classes") for c in classes),
        color=_enum(color, ("white", "black"), "color") if color else None,
    )


def _date(value: Any, name: str) -> date | None:
    if value in (None, ""):
        return None
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ToolInputError(f"{name} must be YYYY-MM-DD") from exc


def _enum(value: Any, allowed: tuple[str, ...], name: str) -> str:
    if value not in allowed:
        raise ToolInputError(f"{name} must be one of: {', '.join(allowed)}")
    return str(value)


def _int(a: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    value = a.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolInputError(f"{key} must be an integer")
    return max(lo, min(hi, value))


def _text(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ToolInputError(f"{name} must be a non-empty string")
    return value.strip()


def _records(df: pd.DataFrame, limit: int = MAX_ROWS) -> list[dict[str, Any]]:
    return [{str(k): v for k, v in r.items()} for r in df.head(limit).to_dict("records")]


def _is_list(value: Any) -> bool:
    return hasattr(value, "__len__") and not isinstance(value, str)


def _score_text(cp: int | None, mate: int | None) -> str:
    if mate == 0:
        return "checkmated"
    if mate is not None:
        return f"mate in {abs(mate)} for {'side to move' if mate > 0 else 'the opponent'}"
    return f"{(cp or 0) / 100:+.2f}"


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + " …"


def _dumps(value: Any) -> str:
    return json.dumps(_clean(value), ensure_ascii=False, separators=(",", ":"))


def _clean(value: Any) -> Any:
    """JSON-safe copy: NaN/NA -> null, floats rounded, numpy and timestamps converted."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if hasattr(value, "tolist"):  # numpy arrays and scalars
        return _clean(value.tolist())
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 3)
    if isinstance(value, (bool, int, str)):
        return value
    return str(value)
