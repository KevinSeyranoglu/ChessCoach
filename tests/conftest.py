"""Shared fixtures: a small ingested database and synthetic engine evaluations."""

from __future__ import annotations

import random
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from chesscoach.config import Config, load_config
from chesscoach.db import connect, run
from chesscoach.db.ingest import ingest
from chesscoach.engine.cache import open_cache, register_settings, settings_id
from tests.factories import USER, make_raw_game, write_month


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


def fake_evals(cfg: Config, seed: int = 7) -> dict[int, list[tuple[Any, ...]]]:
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


def write_cache(cfg: Config, evals: dict[int, list[tuple[Any, ...]]]) -> str:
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
