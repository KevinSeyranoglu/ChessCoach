from __future__ import annotations

import random
import shutil
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from chesscoach.config import ClassificationConfig, Config, load_config
from chesscoach.db import connect, run
from chesscoach.db.ingest import ingest
from chesscoach.engine.cache import (
    SETTINGS_ID_RE,
    open_cache,
    register_settings,
    settings_id,
)
from chesscoach.engine.derive import derive_analysis
from chesscoach.engine.runner import EngineSpec, evaluate, open_engine, run_analysis
from chesscoach.engine.scores import Eval, assess_move, classify, move_accuracy, win_percent
from tests.factories import USER, make_raw_game, write_month

T = ClassificationConfig()
STOCKFISH = shutil.which("stockfish") or (
    "/usr/games/stockfish" if Path("/usr/games/stockfish").exists() else None
)
needs_stockfish = pytest.mark.skipif(STOCKFISH is None, reason="Stockfish not installed")


# --- pure maths ---------------------------------------------------------------


def test_win_percent() -> None:
    assert win_percent(Eval(cp=0)) == pytest.approx(50.0)
    assert win_percent(Eval(cp=100)) == pytest.approx(59.10, abs=0.01)
    assert win_percent(Eval(cp=100)) + win_percent(Eval(cp=-100)) == pytest.approx(100.0)
    assert win_percent(Eval(cp=1000)) == win_percent(Eval(cp=5000))  # clamped
    assert win_percent(Eval(mate=3)) == 100.0
    assert win_percent(Eval(mate=-2)) == 0.0
    assert win_percent(Eval(mate=0)) == 0.0  # side to move is checkmated


def test_eval_requires_exactly_one_score() -> None:
    with pytest.raises(ValueError):
        Eval()
    with pytest.raises(ValueError):
        Eval(cp=1, mate=1)


@pytest.mark.parametrize(
    ("before", "after", "best", "expected_class", "loss"),
    [
        # opponent to move at -50 means the mover kept +50: nothing lost
        (Eval(cp=50), Eval(cp=-50), False, "excellent", 0.0),
        # +300 for me before; afterwards the opponent is +300: a blunder
        (Eval(cp=300), Eval(cp=300), False, "blunder", 50.2),  # 75.1% -> 24.9%
        # delivering mate: the opponent (to move) is checkmated
        (Eval(mate=1), Eval(mate=0), True, "best", 0.0),
        # had mate in 2, now only +200
        (Eval(mate=2), Eval(cp=-200), False, "blunder", 32.4),  # 100% -> 67.6%
        # equal position, then the opponent mates in 1
        (Eval(cp=0), Eval(mate=1), False, "blunder", 50.0),
    ],
)
def test_assess_move_perspective_and_mates(
    before: Eval, after: Eval, best: bool, expected_class: str, loss: float
) -> None:
    q = assess_move(before, after, best, T)
    assert q.classification == expected_class
    assert q.win_loss == pytest.approx(loss, abs=0.1)


def test_any_checkmate_counts_as_best() -> None:
    # The engine preferred a different mate in one; the played move also mates.
    assert assess_move(Eval(mate=1), Eval(mate=0), False, T).classification == "best"


def test_engine_noise_never_gives_negative_loss() -> None:
    q = assess_move(Eval(cp=20), Eval(cp=-60), False, T)  # reply looks better than promised
    assert q.win_loss == 0.0
    assert q.cp_loss == 0


def test_classification_boundaries() -> None:
    assert classify(2.0, False, T) == "excellent"
    assert classify(2.01, False, T) == "good"
    assert classify(10.0, False, T) == "inaccuracy"
    assert classify(20.0, False, T) == "mistake"
    assert classify(20.01, False, T) == "blunder"
    assert classify(35.0, True, T) == "best"  # the engine's own move is never penalised


def test_move_accuracy() -> None:
    assert move_accuracy(0.0) == pytest.approx(100.0, abs=0.01)
    assert move_accuracy(10.0) == pytest.approx(63.58, abs=0.05)
    assert move_accuracy(100.0) == 0.0


def test_settings_id() -> None:
    sid = settings_id("Stockfish 17.1", 300_000, 3)
    assert sid == "stockfish-17.1:n300000:pv3"
    assert SETTINGS_ID_RE.match(sid)


def test_terminal_positions_need_no_engine() -> None:
    class NoEngine:
        def analyse(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("engine must not be called")

    mated = "R5k1/5ppp/8/8/8/8/5PPP/6K1 b - -"
    stalemate = "7k/5Q2/6K1/8/8/8/8/8 b - -"
    assert evaluate(NoEngine(), mated, 1000, 3)[0][2:4] == (None, 0)  # type: ignore[arg-type]
    assert evaluate(NoEngine(), stalemate, 1000, 3)[0][2:4] == (0, None)  # type: ignore[arg-type]


# --- SQL derivation agrees with the Python reference ----------------------------


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    path = tmp_path / "config.toml"
    path.write_text(
        f'[chesscom]\nusername = "{USER}"\n[engine]\nnodes = 5000\ndeep_nodes = 20000\n',
        encoding="utf-8",
    )
    return load_config(path, env={})


@pytest.fixture
def ingested(cfg: Config) -> Config:
    games = [
        make_raw_game("g1", moves="e4 e5 Nf3 Nc6 Bc4 Nd4 Nxe5", start=datetime(2025, 1, 1)),
        make_raw_game("g2", moves="d4 d5 c4 e6", start=datetime(2025, 1, 2)),
        make_raw_game("g3", moves="e4 f5 exf5 g5 Qh5#", start=datetime(2025, 1, 3)),
    ]
    write_month(cfg.paths.raw_dir, 2025, 1, games)
    ingest(cfg, workers=1)
    return cfg


def _fake_evals(cfg: Config, seed: int = 7) -> dict[int, list[tuple[Any, ...]]]:
    """Random but valid side-to-move evals for every position. The best move equals
    the played move about a third of the time; most positions get a second line."""
    rng = random.Random(seed)
    with connect(cfg.paths.db_path, read_only=True) as con:
        moves = run(con, "SELECT position_before, uci, position_after FROM moves")
    played: dict[int, str] = {}
    keys: set[int] = set()
    for before, uci, after in moves:
        played.setdefault(int(before), str(uci))
        keys.update((int(before), int(after)))

    def score() -> tuple[int | None, int | None]:
        if rng.random() < 0.1:
            return None, rng.choice([-3, -1, 1, 2, 4])
        return rng.randint(-1500, 1500), None

    evals: dict[int, list[tuple[Any, ...]]] = {}
    for key in sorted(keys):
        best = played.get(key) if rng.random() < 0.35 else "a1a2"
        cp, mate = score()
        lines = [(key, 1, best, cp, mate)]
        if rng.random() < 0.8:
            cp2, mate2 = score()
            lines.append((key, 2, "h1h2", cp2, mate2))
        evals[key] = lines
    return evals


def _write_cache(cfg: Config, evals: dict[int, list[tuple[Any, ...]]]) -> str:
    sid = settings_id("Synthetic", cfg.engine.nodes, cfg.engine.multipv)
    with open_cache(cfg.paths.engine_cache_path) as cache:
        register_settings(cache, sid, "Synthetic", cfg.engine.nodes, cfg.engine.multipv)
        for lines in evals.values():
            for key, rank, move, cp, mate in lines:
                run(
                    cache,
                    "INSERT INTO evals VALUES (?, ?, ?, ?, ?, ?, 1, 1, 1, '', 'line')",
                    [key, sid, rank, move, cp, mate],
                )
    return sid


def test_sql_derivation_matches_python_reference(ingested: Config) -> None:
    cfg = ingested
    evals = _fake_evals(cfg)
    _write_cache(cfg, evals)

    report = derive_analysis(cfg)

    assert report is not None and report.games == 3
    with connect(cfg.paths.db_path, read_only=True) as con:
        rows = run(
            con,
            """
            SELECT mv.position_before, mv.position_after, mv.uci, ma.played_best,
                   ma.win_before, ma.win_after, ma.win_loss, ma.cp_loss,
                   ma.accuracy, ma.classification, ma.missed_mate
            FROM move_analysis ma JOIN moves mv USING (game_id, ply)
            """,
        )
    assert len(rows) == report.moves == 7 + 4 + 5
    for before_key, after_key, uci, played_best, wb, wa, wl, cpl, acc, cls, missed in rows:
        b = evals[int(before_key)][0]
        a = evals[int(after_key)][0]
        q = assess_move(Eval(cp=b[3], mate=b[4]), Eval(cp=a[3], mate=a[4]), b[2] == uci, T)
        assert played_best == (b[2] == uci or a[4] == 0)
        assert (wb, wa, wl) == pytest.approx((q.win_before, q.win_after, q.win_loss))
        assert cpl == q.cp_loss
        assert acc == pytest.approx(q.accuracy)
        assert cls == q.classification
        mate_after_mover = -a[4] if a[4] is not None else None
        kept_mate = mate_after_mover is not None and mate_after_mover >= 0
        assert missed == (b[4] is not None and b[4] > 0 and not kept_mate)


def test_incomplete_games_are_left_out(ingested: Config) -> None:
    cfg = ingested
    evals = _fake_evals(cfg)
    with connect(cfg.paths.db_path, read_only=True) as con:
        last = run(con, "SELECT position_after FROM moves WHERE game_id = 'g2' AND ply = 4")
    del evals[int(last[0][0])]
    _write_cache(cfg, evals)

    report = derive_analysis(cfg)

    assert report is not None and report.games == 2
    with connect(cfg.paths.db_path, read_only=True) as con:
        assert run(con, "SELECT count(*) FROM move_analysis WHERE game_id = 'g2'") == [(0,)]


def test_critical_moments_are_ranked_and_capped(ingested: Config) -> None:
    cfg = ingested
    _write_cache(cfg, _fake_evals(cfg))
    derive_analysis(cfg)
    with connect(cfg.paths.db_path, read_only=True) as con:
        rows = run(
            con,
            """
            SELECT game_id, moment_rank, kind
            FROM critical_moments ORDER BY game_id, moment_rank
            """,
        )
    assert rows, "random evals should produce some mistakes"
    for game_id in {r[0] for r in rows}:
        ranks = [r[1] for r in rows if r[0] == game_id]
        assert ranks == list(range(1, len(ranks) + 1))
        assert len(ranks) <= 5
    assert all(r[2] in ("mistake", "blunder", "missed_mate") for r in rows)


def test_derive_is_noop_without_cache(ingested: Config) -> None:
    assert derive_analysis(ingested) is None


def test_rebuild_then_derive_gives_same_analysis(ingested: Config) -> None:
    _write_cache(ingested, _fake_evals(ingested))
    first = derive_analysis(ingested)
    ingest(ingested, rebuild=True, workers=1)  # drops move_analysis with the rest
    assert derive_analysis(ingested) == first


# --- real Stockfish -------------------------------------------------------------


@pytest.fixture
def spec() -> EngineSpec:
    assert STOCKFISH is not None
    return EngineSpec(STOCKFISH, nodes=20_000, multipv=3, hash_mb=16)


@pytest.fixture
def engine(spec: EngineSpec) -> Iterator[Any]:
    with open_engine(spec) as eng:
        yield eng


@needs_stockfish
def test_finds_mate_in_one(engine: Any, spec: EngineSpec) -> None:
    rows = evaluate(engine, "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - -", spec.nodes, spec.multipv)
    assert rows[0][:4] == (1, "a1a8", None, 1)
    assert rows[0][8].startswith("Ra8#")


@needs_stockfish
def test_scores_are_side_to_move_pov(engine: Any, spec: EngineSpec) -> None:
    # The side to move can take a free queen (and keeps a rook, so it is winning),
    # once as White and once as Black: both must come out strongly positive.
    white = evaluate(engine, "4k3/8/8/3q4/4P3/8/8/R3K3 w - -", spec.nodes, 1)[0]
    black = evaluate(engine, "r3k3/8/8/4p3/3Q4/8/8/4K3 b - -", spec.nodes, 1)[0]
    assert white[1] == "e4d5" and white[2] is not None and white[2] > 300
    assert black[1] == "e5d4" and black[2] is not None and black[2] > 300


@needs_stockfish
def test_evaluation_is_deterministic(engine: Any, spec: EngineSpec) -> None:
    epd = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq -"
    assert evaluate(engine, epd, spec.nodes, 3) == evaluate(engine, epd, spec.nodes, 3)


@needs_stockfish
def test_full_pipeline_with_worker_pool(ingested: Config) -> None:
    cfg = ingested
    report = run_analysis(cfg, workers=2)
    assert report.positions_analysed == report.positions_needed > 0
    assert report.derived is not None and report.derived.games == 3

    again = run_analysis(cfg, workers=2)  # everything is cached now
    assert again.positions_analysed == 0
    with connect(cfg.paths.db_path, read_only=True) as con:
        # 5. Qh5# delivers mate: the engine's best move, nothing lost
        assert run(
            con,
            "SELECT played_best, win_loss FROM move_analysis WHERE game_id = 'g3' AND ply = 5",
        ) == [(True, 0.0)]
