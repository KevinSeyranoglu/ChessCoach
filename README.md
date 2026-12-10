# ChessCoach

Personal chess intelligence platform: collects your Chess.com games, stores them in
DuckDB, analyses them with Stockfish, and (later) uses Claude as a coach that answers
from evidence in your own games.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp config.toml.example config.toml   # set [chesscom].username
cp .env.example .env                 # optional; API key needed from M7
```

Stockfish is needed from milestone M4: `sudo apt install stockfish`, or download the
official binary and set `[engine].path`.

## Usage

```bash
.venv/bin/chesscoach show-config     # resolved config + Stockfish check
.venv/bin/chesscoach --help
```

## Configuration

`config.toml` (see `config.toml.example` for every key and its default). Precedence:
environment variables > `.env` > `config.toml` > defaults. Relative paths resolve
against the config file's directory. Unknown keys are rejected, so typos fail loudly.

| Variable | Purpose |
|---|---|
| `CHESSCOACH_USERNAME` | Overrides `[chesscom].username` |
| `ANTHROPIC_API_KEY` | Claude coach (M7+) |

## Data layout

```
data/raw/{user}/{YYYY}/{MM}.json   untouched API responses (source of truth)
data/chess.duckdb                  analytical DB, rebuildable from raw/
data/engine_cache.duckdb           Stockfish evaluations, kept across rebuilds
```

## Development

```bash
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy
```

## Status

| Milestone | Scope | State |
|---|---|---|
| M0 | Scaffold, config, logging, CLI, tests | done |
| M1 | Chess.com collection | pending |
| M2 | PGN parsing + DuckDB ETL | pending |
| M3 | Descriptive stats + first dashboard page | pending |
| M4 | Stockfish analysis | pending |
| M5 | Engine-based stats + pattern tags | pending |
| M6 | Full dashboard | pending |
| M7 | Claude coach | pending |
| M8 | Knowledge base (RAG) | pending |
| M9 | Automated updates + reports | pending |
