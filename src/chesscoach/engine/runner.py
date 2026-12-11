"""Running Stockfish over many positions, and the `analyze` pipeline.

Each worker process owns one Stockfish with Threads=1 and searches a fixed
number of nodes. With one thread, a node limit and the hash cleared before every
position (``ucinewgame``), a position's evaluation is deterministic — the same
settings give the same result on every run, which a depth or time limit with
several threads does not. Parallelism comes from running many such engines.

Positions are taken newest-game-first and written to the cache in batches, so an
interrupted run keeps its progress and the next run continues where it stopped.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import shutil
import signal
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import chess
import chess.engine
import duckdb
import pyarrow as pa

from chesscoach.config import Config
from chesscoach.db import connect, run
from chesscoach.engine.cache import (
    EVAL_COLUMNS,
    cached_keys,
    open_cache,
    register_settings,
    settings_id,
)
from chesscoach.engine.derive import DeriveReport, derive_analysis

log = logging.getLogger(__name__)

CHUNK_SIZE = 16  # positions per worker task
FLUSH_EVERY = 1024  # positions buffered before writing to the cache
PROGRESS_EVERY_S = 15.0
PV_PLIES = 12

# (rank, move_uci, cp, mate, depth, seldepth, nodes, pv_uci, pv_san)
LineRow = tuple[
    int, str | None, int | None, int | None, int | None, int | None, int | None, str, str
]


class EngineError(RuntimeError):
    """Stockfish is missing or failed."""


@dataclass(frozen=True)
class EngineSpec:
    path: str
    nodes: int
    multipv: int
    hash_mb: int


@dataclass
class AnalysisReport:
    settings_id: str
    engine: str
    positions_needed: int
    positions_cached: int
    positions_analysed: int
    seconds: float
    derived: DeriveReport | None = None


def resolve_engine(path: str) -> str:
    # Debian/Ubuntu install to /usr/games, which is not on every shell's PATH.
    found = shutil.which(path) or shutil.which(path, path="/usr/games:/usr/local/games")
    if found:
        return found
    if Path(path).is_file():
        return path
    raise EngineError(
        f"Stockfish not found ({path!r}). Install it (e.g. `sudo apt install stockfish`) "
        "or set [engine].path in config.toml."
    )


def open_engine(spec: EngineSpec) -> chess.engine.SimpleEngine:
    engine = chess.engine.SimpleEngine.popen_uci(spec.path)
    engine.configure({"Threads": 1, "Hash": spec.hash_mb})
    return engine


def engine_name(path: str) -> str:
    with chess.engine.SimpleEngine.popen_uci(path) as engine:
        return str(engine.id.get("name", "unknown"))


def evaluate(
    engine: chess.engine.SimpleEngine, epd: str, nodes: int, multipv: int
) -> list[LineRow]:
    """Top lines for one position, scores from the side to move's point of view."""
    board, _ = chess.Board.from_epd(epd)
    if board.is_checkmate():
        return [(1, None, None, 0, 0, 0, 0, "", "")]
    if board.is_stalemate() or board.is_insufficient_material():
        return [(1, None, 0, None, 0, 0, 0, "", "")]

    # A fresh `game` object makes python-chess send ucinewgame, clearing the hash.
    infos = engine.analyse(board, chess.engine.Limit(nodes=nodes), multipv=multipv, game=object())
    rows: list[LineRow] = []
    for rank, info in enumerate(infos, start=1):
        score = info["score"].relative
        pv = info.get("pv", [])[:PV_PLIES]
        line = board.copy(stack=False)
        sans = []
        for move in pv:
            sans.append(line.san(move))
            line.push(move)
        rows.append(
            (
                rank,
                pv[0].uci() if pv else None,
                score.score(),
                score.mate(),
                info.get("depth"),
                info.get("seldepth"),
                info.get("nodes"),
                " ".join(m.uci() for m in pv),
                " ".join(sans),
            )
        )
    return rows


# --- worker process state ---------------------------------------------------------
_worker_engine: chess.engine.SimpleEngine | None = None
_worker_spec: EngineSpec | None = None


def _init_worker(spec: EngineSpec) -> None:
    global _worker_engine, _worker_spec
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent handles Ctrl-C
    _worker_engine = open_engine(spec)
    _worker_spec = spec


def _work(chunk: Sequence[tuple[int, str]]) -> list[tuple[int, LineRow]]:
    assert _worker_engine is not None and _worker_spec is not None
    spec = _worker_spec
    return [
        (key, row)
        for key, epd in chunk
        for row in evaluate(_worker_engine, epd, spec.nodes, spec.multipv)
    ]


def evaluate_many(
    positions: Sequence[tuple[int, str]],
    spec: EngineSpec,
    workers: int,
    sink: Callable[[list[tuple[int, LineRow]]], None],
) -> int:
    """Evaluate positions, handing results to ``sink`` chunk by chunk. Returns count."""
    chunks = [positions[i : i + CHUNK_SIZE] for i in range(0, len(positions), CHUNK_SIZE)]
    done = 0
    if workers <= 1:
        with open_engine(spec) as engine:
            for chunk in chunks:
                sink(
                    [
                        (k, r)
                        for k, e in chunk
                        for r in evaluate(engine, e, spec.nodes, spec.multipv)
                    ]
                )
                done += len(chunk)
        return done

    # spawn: workers must not inherit the parent's open DuckDB handles.
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, initargs=(spec,)) as pool:
        try:
            for result in pool.imap_unordered(_work, chunks):
                sink(result)
                done += len({k for k, _ in result})
        except KeyboardInterrupt:
            pool.terminate()
            raise
    return done


def select_positions(
    cfg: Config, *, games: int | None, since: date | None, deep: bool
) -> list[tuple[int, str]]:
    """Positions to evaluate, most recent games first, without duplicates."""
    with connect(cfg.paths.db_path, read_only=True) as con:
        if deep:
            if not _has_table(con, "critical_moments"):
                raise EngineError("No critical moments yet; run `chesscoach analyze` first.")
            sql = """
                SELECT mv.position_before, p.epd
                FROM critical_moments c
                JOIN moves mv USING (game_id, ply)
                JOIN games g USING (game_id)
                JOIN positions p ON p.position_key = mv.position_before
                WHERE g.end_time >= coalesce($since, g.end_time)
                GROUP BY ALL ORDER BY max(g.end_time) DESC, 1
            """
            rows = run(con, sql, {"since": since})
        else:
            limit = "LIMIT $limit" if games else ""
            sql = f"""
                WITH target AS (
                    SELECT game_id, end_time, ply_count FROM games
                    WHERE is_standard AND ply_count > 0
                      AND end_time >= coalesce($since, end_time)
                    ORDER BY end_time DESC {limit}
                ), needed AS (
                    SELECT mv.position_before AS key, t.end_time
                    FROM moves mv JOIN target t USING (game_id)
                    UNION ALL
                    SELECT mv.position_after, t.end_time
                    FROM moves mv JOIN target t USING (game_id)
                    WHERE mv.ply = t.ply_count
                )
                SELECT n.key, p.epd
                FROM needed n JOIN positions p ON p.position_key = n.key
                GROUP BY n.key, p.epd
                ORDER BY max(n.end_time) DESC, n.key
            """
            params: dict[str, object] = {"since": since}
            if games:
                params["limit"] = games
            rows = run(con, sql, params)
    return [(int(k), str(e)) for k, e in rows]


def run_analysis(
    cfg: Config,
    *,
    games: int | None = None,
    since: date | None = None,
    deep: bool = False,
    workers: int | None = None,
    progress: Callable[[int, int, float], None] | None = None,
) -> AnalysisReport:
    nodes = cfg.engine.deep_nodes if deep else cfg.engine.nodes
    wanted = select_positions(cfg, games=games, since=since, deep=deep)
    report = evaluate_positions(cfg, wanted, nodes=nodes, workers=workers, progress=progress)
    report.derived = derive_analysis(cfg)
    return report


def evaluate_positions(
    cfg: Config,
    wanted: Sequence[tuple[int, str]],
    *,
    nodes: int | None = None,
    workers: int | None = None,
    progress: Callable[[int, int, float], None] | None = None,
) -> AnalysisReport:
    """Evaluate (position_key, epd) pairs into the cache, skipping cached ones."""
    path = resolve_engine(cfg.engine.path)
    name = engine_name(path)
    nodes = nodes or cfg.engine.nodes
    spec = EngineSpec(path, nodes, cfg.engine.multipv, cfg.engine.hash_mb)
    sid = settings_id(name, nodes, cfg.engine.multipv)
    n_workers = workers or cfg.engine.effective_workers

    started = time.monotonic()
    with open_cache(cfg.paths.engine_cache_path) as cache:
        register_settings(cache, sid, name, nodes, cfg.engine.multipv)
        have = cached_keys(cache, sid)
        todo = [(k, e) for k, e in wanted if k not in have]
        log.info(
            "%s: %d positions needed, %d cached, %d to analyse with %d worker(s)",
            sid,
            len(wanted),
            len(wanted) - len(todo),
            len(todo),
            n_workers,
        )
        writer = _CacheWriter(cache, sid, len(todo), progress)
        try:
            analysed = evaluate_many(todo, spec, n_workers, writer.add) if todo else 0
        finally:
            writer.flush()

    return AnalysisReport(
        settings_id=sid,
        engine=name,
        positions_needed=len(wanted),
        positions_cached=len(wanted) - len(todo),
        positions_analysed=analysed,
        seconds=time.monotonic() - started,
    )


class _CacheWriter:
    """Buffers engine lines and writes them to the cache in batches."""

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        sid: str,
        total: int,
        progress: Callable[[int, int, float], None] | None,
    ) -> None:
        self.con, self.sid, self.total, self.progress = con, sid, total, progress
        self.buffer: list[tuple[int, LineRow]] = []
        self.positions = 0
        self.buffered_positions = 0
        self.started = time.monotonic()
        self.last_report = self.started

    def add(self, rows: list[tuple[int, LineRow]]) -> None:
        self.buffer.extend(rows)
        new = len({k for k, _ in rows})
        self.positions += new
        self.buffered_positions += new
        if self.buffered_positions >= FLUSH_EVERY:
            self.flush()
        now = time.monotonic()
        if now - self.last_report >= PROGRESS_EVERY_S:
            self.last_report = now
            rate = self.positions / max(now - self.started, 1e-9)
            if self.progress:
                self.progress(self.positions, self.total, rate)
            log.info(
                "analysed %d/%d positions (%.0f/s, ~%.0f min left)",
                self.positions,
                self.total,
                rate,
                (self.total - self.positions) / max(rate, 1e-9) / 60,
            )

    def flush(self) -> None:
        if not self.buffer:
            return
        columns: dict[str, list[object]] = {name: [] for name in EVAL_COLUMNS}
        for key, (rank, move, cp, mate, depth, seldepth, nodes, pv_uci, pv_san) in self.buffer:
            values = (key, self.sid, rank, move, cp, mate, depth, seldepth, nodes, pv_uci, pv_san)
            for name, value in zip(EVAL_COLUMNS, values, strict=True):
                columns[name].append(value)
        table = pa.table(
            {
                name: pa.array(values, type=pa.uint64() if name == "position_key" else None)
                for name, values in columns.items()
            }
        )
        self.con.register("eval_batch", table)
        try:
            run(self.con, "INSERT OR IGNORE INTO evals BY NAME SELECT * FROM eval_batch")
        finally:
            self.con.unregister("eval_batch")
        self.buffer.clear()
        self.buffered_positions = 0


def _has_table(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return bool(run(con, "SELECT 1 FROM duckdb_tables() WHERE table_name = ?", [name]))
