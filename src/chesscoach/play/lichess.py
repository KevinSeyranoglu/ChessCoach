"""Opponent styles beyond the player's own games, measured on Lichess players.

The player's own games only reach opponents rated about 1200 (Chess.com). For stronger
human-like opponents this module samples rated blitz and rapid games from the Lichess
open database (database.lichess.org, released under CC0), analyses them with the same
engine settings and the same arithmetic as the player's games (``evaluate_positions``,
``assess_move``, ``game_phase``), and stores for each 100-point rating band how often
players there choose best / excellent / ... / blundering moves in each phase, plus
what they play in the opening (a small book).

Ratings are Lichess ratings, which run higher than Chess.com's at club level; bands
are labelled as such and never converted.

A month of games is ~30 GB compressed, so only the start of one monthly file is
downloaded (``max_mb``); that holds far more games than a few hundred per band. The
sampled games are kept next to the result for provenance.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, TextIO

import chess
import chess.pgn
import chess.polyglot
import pyarrow as pa
import requests

from chesscoach import __version__
from chesscoach.collect.client import IPv4Adapter
from chesscoach.config import Config
from chesscoach.engine.cache import open_cache
from chesscoach.engine.runner import evaluate_positions
from chesscoach.engine.scores import Eval, assess_move
from chesscoach.pgn.parse import game_phase
from chesscoach.play.core import BOOK_MIN_GAMES, CLASSES, MIN_STYLE_MOVES, PHASES, Style

log = logging.getLogger(__name__)

SOURCE_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
LICENCE = "CC0 1.0 (Lichess open database, https://database.lichess.org/)"
BANDS = tuple(range(1200, 2400, 100))  # band b = players rated b .. b+99
SIDES_PER_BAND = 200  # one player's moves in one game; ~35 moves each
BOOK_PLIES = 16
MIN_PLIES = 20
DEFAULT_MAX_MB = 64
_SPEED = re.compile(r"^Rated (Blitz|Rapid)\b")
_TERMINATIONS = frozenset({"Normal", "Time forfeit"})
_CHUNK = 1 << 20


class LichessError(RuntimeError):
    """The Lichess file could not be fetched or read."""


@dataclass(frozen=True)
class SideMove:
    ply: int
    uci: str
    phase: str
    key_before: int
    key_after: int


@dataclass
class Side:
    """One player's moves in one sampled game."""

    band: int
    color: chess.Color
    moves: list[SideMove] = field(default_factory=list)


@dataclass
class Sample:
    sides: list[Side] = field(default_factory=list)
    positions: dict[int, str] = field(default_factory=dict)  # zobrist key -> EPD
    pgns: list[str] = field(default_factory=list)
    games_scanned: int = 0


def default_month(today: date | None = None) -> str:
    """Two months back: the newest file Lichess has surely published."""
    today = today or date.today()
    year, month = today.year, today.month - 2
    if month < 1:
        year, month = year - 1, month + 12
    return f"{year:04d}-{month:02d}"


def styles_path(cfg: Config) -> Path:
    return cfg.paths.data_dir / "lichess" / "styles.json"


# --- download --------------------------------------------------------------------------------


def download_prefix(
    cfg: Config, url: str, dest: Path, max_bytes: int, session: requests.Session | None = None
) -> Path:
    """The first ``max_bytes`` of ``url`` (kept, so a rerun does not download again)."""
    if dest.exists() and dest.stat().st_size >= max_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    sess = session or requests.Session()
    if cfg.chesscom.ipv4_only:
        sess.mount("https://", IPv4Adapter())
    sess.headers["User-Agent"] = f"chesscoach/{__version__} (personal study tool)"
    part = dest.with_name(dest.name + ".part")
    written = 0
    try:
        with sess.get(url, stream=True, timeout=(5.0, cfg.chesscom.timeout_s)) as resp:
            if resp.status_code == 404:
                raise LichessError(f"{url} does not exist (yet); try an earlier --month.")
            resp.raise_for_status()
            with part.open("wb") as out:
                for chunk in resp.iter_content(_CHUNK):
                    piece = chunk[: max_bytes - written]
                    out.write(piece)
                    written += len(piece)
                    if written >= max_bytes:
                        break
    except requests.RequestException as exc:
        raise LichessError(f"Download failed: {exc}") from exc
    part.replace(dest)
    log.info("downloaded %.1f MB of %s", written / 1e6, url)
    return dest


@contextlib.contextmanager
def pgn_stream(path: Path) -> Iterator[TextIO]:
    """Decompressed text of a (possibly cut-off) .pgn.zst file, via the zstd tool."""
    tool = shutil.which("zstd")
    if tool is None:
        raise LichessError("The zstd tool is needed (e.g. `sudo apt install zstd`).")
    proc = subprocess.Popen(
        [tool, "-dc", "--no-progress", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,  # a cut-off file ends with an error; that is expected
    )
    assert proc.stdout is not None
    try:
        yield io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace")
    finally:
        proc.kill()
        proc.wait()


# --- sampling --------------------------------------------------------------------------------


def wanted_sides(
    headers: chess.pgn.Headers, counts: Counter[int], per_band: int
) -> list[tuple[chess.Color, int]]:
    """Which players of this game still fill a band: rated blitz/rapid humans only."""
    if not _SPEED.match(headers.get("Event", "")):
        return []
    if headers.get("Termination") not in _TERMINATIONS:
        return []
    if "BOT" in (headers.get("WhiteTitle"), headers.get("BlackTitle")):
        return []
    out = []
    for color, tag in ((chess.WHITE, "WhiteElo"), (chess.BLACK, "BlackElo")):
        try:
            band = int(headers.get(tag, "")) // 100 * 100
        except ValueError:
            continue
        if band in BANDS and counts[band] < per_band:
            out.append((color, band))
    return out


class _HeadersFirst(chess.pgn.GameBuilder[chess.pgn.Game]):
    """Skips the moves of games nobody wants, which makes scanning several times faster."""

    def __init__(self, want: Callable[[chess.pgn.Headers], bool]) -> None:
        super().__init__()
        self.want = want

    def end_headers(self) -> chess.pgn.SkipType | None:
        return None if self.want(self.game.headers) else chess.pgn.SKIP


def sample_games(
    handle: TextIO, per_band: int = SIDES_PER_BAND, max_games: int | None = None
) -> Sample:
    sample = Sample()
    counts: Counter[int] = Counter()

    def want(headers: chess.pgn.Headers) -> bool:
        return bool(wanted_sides(headers, counts, per_band))

    # The last game of a cut-off file may be incomplete: a game is used only once the
    # next one has been read, so the file's last game is never used.
    held: chess.pgn.Game | None = None
    while True:
        game = chess.pgn.read_game(handle, Visitor=lambda: _HeadersFirst(want))
        if game is None:
            break
        if held is not None:
            _take(held, sample, counts, per_band)
            held = None
        sample.games_scanned += 1
        if game.next() is not None:
            held = game
        if all(counts[b] >= per_band for b in BANDS):
            break
        if max_games is not None and sample.games_scanned >= max_games:
            break
    return sample


def _take(game: chess.pgn.Game, sample: Sample, counts: Counter[int], per_band: int) -> None:
    moves = list(game.mainline_moves())
    sides = wanted_sides(game.headers, counts, per_band)
    if len(moves) < MIN_PLIES or not sides:
        return
    taken = {color: Side(band, color) for color, band in sides}
    board = game.board()
    for move in moves:
        side = taken.get(board.turn)
        if side is None:
            board.push(move)
            continue
        key_before = chess.polyglot.zobrist_hash(board)
        sample.positions.setdefault(key_before, board.epd())
        ply = board.ply() + 1
        phase = game_phase(board, ply)
        board.push(move)
        key_after = chess.polyglot.zobrist_hash(board)
        sample.positions.setdefault(key_after, board.epd())
        side.moves.append(SideMove(ply, move.uci(), phase, key_before, key_after))
    for side in taken.values():
        sample.sides.append(side)
        counts[side.band] += 1
    sample.pgns.append(str(game))


# --- measuring -------------------------------------------------------------------------------


def classify_sample(cfg: Config, sample: Sample, sid: str) -> dict[str, Any]:
    """Per band: move-quality counts per phase and an opening book, from cached evals."""
    evals = _rank1(cfg, sid, list(sample.positions))
    bands: dict[int, dict[str, Any]] = {}
    books: dict[int, defaultdict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for side in sample.sides:
        band = bands.setdefault(
            side.band,
            {"sides": 0, "moves": 0, "counts": {p: dict.fromkeys(CLASSES, 0) for p in PHASES}},
        )
        band["sides"] += 1
        for m in side.moves:
            before, after = evals.get(m.key_before), evals.get(m.key_after)
            if before is None or after is None:
                continue
            best_move, before_eval = before
            q = assess_move(before_eval, after[1], m.uci == best_move, cfg.classification)
            band["counts"][m.phase][q.classification] += 1
            band["moves"] += 1
            if m.ply <= BOOK_PLIES:
                books[side.band][f"{m.key_before:016x}"][m.uci] += 1
    for b, band in bands.items():
        band["book"] = {
            key: dict(moves)
            for key, moves in books[b].items()
            if sum(moves.values()) >= BOOK_MIN_GAMES
        }
    return {str(b): bands[b] for b in sorted(bands)}


def _rank1(cfg: Config, sid: str, keys: list[int]) -> dict[int, tuple[str | None, Eval]]:
    with open_cache(cfg.paths.engine_cache_path) as cache:
        cache.register("wanted", pa.table({"position_key": pa.array(keys, type=pa.uint64())}))
        rows = cache.execute(
            """
            SELECT e.position_key, e.move_uci, e.cp, e.mate
            FROM evals e JOIN wanted USING (position_key)
            WHERE e.settings_id = ? AND e.rank = 1
            """,
            [sid],
        ).fetchall()
    return {
        int(key): (move, Eval(mate=int(mate)) if mate is not None else Eval(cp=int(cp or 0)))
        for key, move, cp, mate in rows
    }


@dataclass
class BuildReport:
    path: Path
    month: str
    games_scanned: int
    sides: int
    positions: int
    positions_analysed: int
    bands: dict[int, int]  # band -> moves measured


def build_styles(
    cfg: Config,
    *,
    month: str | None = None,
    per_band: int = SIDES_PER_BAND,
    max_mb: int = DEFAULT_MAX_MB,
    workers: int | None = None,
    progress: Callable[[int, int, float], None] | None = None,
) -> BuildReport:
    """Download, sample, analyse and measure; writes ``data/lichess/styles.json``."""
    month = month or default_month()
    url = SOURCE_URL.format(month=month)
    folder = styles_path(cfg).parent
    raw = download_prefix(cfg, url, folder / Path(url).name, max_mb * 1_000_000)
    with pgn_stream(raw) as handle:
        sample = sample_games(handle, per_band)
    log.info("sampled %d sides from %d games", len(sample.sides), sample.games_scanned)
    (folder / f"sample-{month}.pgn").write_text("\n\n".join(sample.pgns), encoding="utf-8")

    report = evaluate_positions(
        cfg, list(sample.positions.items()), workers=workers, progress=progress
    )
    bands = classify_sample(cfg, sample, report.settings_id)
    out = {
        "_about": "Move-quality mix and opening moves of Lichess players by rating band "
        "(Lichess ratings), measured like the player's own games. Regenerate with "
        "`chesscoach lichess-styles`.",
        "source": url,
        "licence": LICENCE,
        "downloaded_bytes": raw.stat().st_size,
        "downloaded_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        "games_scanned": sample.games_scanned,
        "engine_settings": report.settings_id,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "bands": bands,
    }
    path = styles_path(cfg)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return BuildReport(
        path=path,
        month=month,
        games_scanned=sample.games_scanned,
        sides=len(sample.sides),
        positions=len(sample.positions),
        positions_analysed=report.positions_analysed,
        bands={int(b): v["moves"] for b, v in bands.items()},
    )


# --- using it --------------------------------------------------------------------------------


def load_styles(path: Path) -> dict[str, Any] | None:
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data


def available_bands(data: dict[str, Any] | None) -> list[int]:
    if not data:
        return []
    return sorted(int(b) for b, v in data["bands"].items() if v["moves"] >= MIN_STYLE_MOVES)


def band_style(data: dict[str, Any], band: int) -> Style:
    entry = data["bands"][str(band)]
    shares = {
        p: {c: n / (sum(entry["counts"][p].values()) or 1) for c, n in entry["counts"][p].items()}
        for p in PHASES
    }
    return Style(band, shares, int(entry["moves"]), 50).calibrated()


def band_book(
    data: dict[str, Any], band: int
) -> Callable[[chess.Board], list[tuple[chess.Move, int]]]:
    """What Lichess players of this band played here (only positions seen often enough)."""
    book: dict[str, dict[str, int]] = data["bands"][str(band)]["book"]

    def lookup(board: chess.Board) -> list[tuple[chess.Move, int]]:
        entry = book.get(f"{chess.polyglot.zobrist_hash(board):016x}", {})
        moves = [(chess.Move.from_uci(u), n) for u, n in entry.items()]
        return [(m, n) for m, n in moves if m in board.legal_moves]

    return lookup
