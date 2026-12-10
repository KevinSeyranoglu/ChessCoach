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
.venv/bin/chesscoach sync            # download new/changed monthly archives
.venv/bin/chesscoach sync --from 2024-01 --to 2024-06   # override the configured range
.venv/bin/chesscoach sync --force    # re-download everything in range
.venv/bin/chesscoach --help
```

### How `sync` stays incremental

Each month is saved byte-for-byte as `data/raw/{user}/{YYYY}/{MM}.json` and recorded in
`data/raw/{user}/manifest.json` (ETag, SHA-256, game count, fetch time). A month is
*final* — never requested again — once we hold a copy fetched at least 2 days after it
ended (late-finishing games can appear briefly after midnight UTC). Any other month is
re-requested with `If-None-Match`, so an unchanged month costs one 304 response.

Requests are sequential with a delay between them. HTTP 429/5xx and connection errors
are retried with exponential backoff (honouring `Retry-After`). A month that still fails
is reported, leaves no partial file, and is retried on the next run; exit code is 1.

The original PGN of every game is preserved verbatim inside the raw JSON (`pgn`
field), together with metadata the PGN lacks (`uuid`, `time_class`, `rules`,
Chess.com accuracies). Duplicates are resolved by `uuid` during ingest (M2).

Observed API behaviour (validated against a real 10.7k-game history):

- Monthly archives are bucketed by US Pacific time, not UTC: a month's file holds games
  ending up to ~8 h into the next UTC month. The 2-day grace covers this; analysis
  dates games by their UTC `end_time`, never by archive month.
- Results include `aborted`, which Chess.com excludes from win/loss records. Treat it
  as "no result", not as a loss.

If the first request hangs for minutes, your network probably has broken IPv6; set
`ipv4_only = true` under `[chesscom]`.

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
| M1 | Chess.com collection | done |
| M2 | PGN parsing + DuckDB ETL | pending |
| M3 | Descriptive stats + first dashboard page | pending |
| M4 | Stockfish analysis | pending |
| M5 | Engine-based stats + pattern tags | pending |
| M6 | Full dashboard | pending |
| M7 | Claude coach | pending |
| M8 | Knowledge base (RAG) | pending |
| M9 | Automated updates + reports | pending |
