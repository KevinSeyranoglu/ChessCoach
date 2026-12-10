"""Synthetic Chess.com game records for tests (no real games are used)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

USER = "test_user"
OPPONENT = "rival_player"

DRAW = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}


def _clock(seconds: float) -> str:
    whole = int(seconds)
    tenths = round((seconds - whole) * 10)
    return f"{whole // 3600}:{whole % 3600 // 60:02d}:{whole % 60:02d}.{tenths}"


def make_pgn(
    moves: list[str],
    *,
    result: str,
    clocks: list[float] | None = None,
    headers: dict[str, str] | None = None,
    start_ply_black: bool = False,
) -> str:
    tags = {"Event": "Live Chess", "Site": "Chess.com", "Result": result, **(headers or {})}
    lines = [f'[{k} "{v}"]' for k, v in tags.items()]
    tokens: list[str] = []
    for i, san in enumerate(moves):
        ply = i + (1 if start_ply_black else 0)
        number = ply // 2 + 1
        tokens.append(f"{number}." if ply % 2 == 0 else f"{number}...")
        tokens.append(san)
        if clocks is not None:
            tokens.append(f"{{[%clk {_clock(clocks[i])}]}}")
    tokens.append(result)
    return "\n".join(lines) + "\n\n" + " ".join(tokens) + "\n"


def make_raw_game(
    uuid: str,
    *,
    moves: str = "e4 e5 Nf3 Nc6",
    clocks: list[float] | None = None,
    white: str = USER,
    black: str = OPPONENT,
    white_result: str = "win",
    black_result: str = "resigned",
    time_control: str = "180",
    time_class: str = "blitz",
    rules: str = "chess",
    rated: bool = True,
    white_rating: int = 1200,
    black_rating: int = 1250,
    start: datetime = datetime(2025, 1, 10, 12, 0, 0),
    duration_s: int = 300,
    fen: str | None = None,
    eco: str = "C44",
    eco_url: str = "https://www.chess.com/openings/Kings-Pawn-Opening-Kings-Knight-2...Nc6",
    accuracies: dict[str, float] | None = None,
) -> dict[str, Any]:
    if white_result == "win":
        result = "1-0"
    elif black_result == "win":
        result = "0-1"
    elif white_result in DRAW:
        result = "1/2-1/2"
    else:
        result = "*"
    headers = {
        "Date": start.strftime("%Y.%m.%d"),
        "White": white,
        "Black": black,
        "UTCDate": start.strftime("%Y.%m.%d"),
        "UTCTime": start.strftime("%H:%M:%S"),
        "WhiteElo": str(white_rating),
        "BlackElo": str(black_rating),
        "TimeControl": time_control,
        "ECO": eco,
        "ECOUrl": eco_url,
    }
    if fen:
        headers.update({"SetUp": "1", "FEN": fen})
        if rules == "chess960":
            headers["Variant"] = "Chess960"
    pgn = make_pgn(
        moves.split(),
        result=result,
        clocks=clocks,
        headers=headers,
        start_ply_black=bool(fen and fen.split()[1] == "b"),
    )
    raw: dict[str, Any] = {
        "uuid": uuid,
        "url": f"https://www.chess.com/game/live/{uuid}",
        "pgn": pgn,
        "end_time": int(start.replace(tzinfo=UTC).timestamp()) + duration_s,
        "time_control": time_control,
        "time_class": time_class,
        "rules": rules,
        "rated": rated,
        "eco": eco_url,
        "white": {"username": white, "rating": white_rating, "result": white_result},
        "black": {"username": black, "rating": black_rating, "result": black_result},
    }
    if accuracies:
        raw["accuracies"] = accuracies
    return raw


def write_month(
    raw_dir: Path, year: int, month: int, games: list[dict[str, Any]], user: str = USER
) -> Path:
    path = raw_dir / user / f"{year:04d}" / f"{month:02d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"games": games}), encoding="utf-8")
    return path
