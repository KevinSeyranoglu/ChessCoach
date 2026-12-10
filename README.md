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
.venv/bin/chesscoach ingest          # load new/changed months into data/chess.duckdb
.venv/bin/chesscoach rebuild         # drop tables and reload everything from data/raw
.venv/bin/chesscoach check           # integrity checks + table fingerprints
.venv/bin/chesscoach dashboard       # analytics dashboard at http://localhost:8501
.venv/bin/chesscoach --help
```

## Database (DuckDB)

| Object | Grain | Notes |
|---|---|---|
| `games` | one row per game | metadata, ratings, outcome from your perspective (`my_*`/`opp_*`), opening, original PGN |
| `moves` | one row per (game, ply) | SAN/UCI, flags, clock, time spent, phase, material balance, position keys |
| `positions` | one row per unique position | Polyglot Zobrist key → EPD; transpositions share a key, so the engine analyses each once |
| `game_facts` (view) | one row per game | `games` plus reconstructed pre-game ratings, `rating_diff`, Elo `expected_score`, `move_count`, `month` — use this for analysis |
| `players` (view) | one row per opponent | games, first/last played, last rating, your average score |
| `openings` (view) | one row per opening | standard games only |
| `ingest_log`, `ingest_errors` | per month / per bad game | what was loaded from which raw file hash |

Design notes:

- **Incremental by content.** A month is reloaded only when its raw file's SHA-256 changes;
  reloading replaces that month's games, so `ingest` is idempotent. `rebuild` produces
  tables identical to an incremental build — `check` prints order-independent
  fingerprints so this is verifiable.
- **Outcome semantics.** `my_outcome` is `win`/`draw`/`loss`/`aborted`; `my_score` is NULL
  for aborted games, so `avg(my_score)` matches Chess.com records.
- **Time.** All timestamps are UTC. `time_spent_s` = previous clock + increment − clock;
  daily games have no clock data.
- **Phase** is a heuristic: endgame once ≤ 6 non-pawn, non-king pieces remain, opening for
  the first 20 plies, middlegame otherwise.
- **Non-standard games** (Chess960, odds) are stored with `is_standard = false` and
  `initial_fen`; analysis should filter on `is_standard`.
- **Indexing.** Only primary keys. DuckDB serves range filters from per-block min/max
  zone maps, which is why ingest inserts games in `end_time` order.
- **Ratings are post-game.** Chess.com's per-game `rating` is the rating *after* that game
  (on the real data, rating changes follow the game's own result 100% of the time).
  `game_facts` reconstructs pre-game ratings: mine from the change since my previous rated
  game in the same pool, the opponent's by assuming the change was zero-sum. Expected
  scores use these, so a result never leaks into its own prediction.
- **Schema changes** bump `SCHEMA_VERSION`; `ingest` then refuses and asks for `rebuild`.

Example query — average seconds per move by phase in your blitz games:

```sql
SELECT phase, avg(time_spent_s)
FROM moves JOIN games USING (game_id)
WHERE is_mine AND time_class = 'blitz'
GROUP BY phase;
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

## Dashboard

`chesscoach dashboard` starts a Streamlit app. Filters in the sidebar (period, time
control, colour, opponent pre-game rating, opening, rated-only) apply to every chart.

The **Overview** page shows headline performance (score with a 95% Wilson interval and
score relative to the Elo expectation), rating progression, score against opponent
strength vs. the Elo curve, results by time control and colour, how games are decided,
and month-by-month score. Every chart has a table equivalent under *Data tables*.

Statistical conventions (`stats/`):

- Analysis excludes aborted games and non-standard variants.
- Scores count a draw as half a point; intervals are 95% Wilson intervals on the score.
- "Vs. expected" = actual score − Elo expected score, in percentage points.
- Rating-difference buckets are 10 points wide, clamped at < −40 / ≥ +40, because
  Chess.com pairs closely (~96% of games are within ±35 points).
- The dashboard opens short-lived read-only connections, so `ingest` can update the
  database while it is running; cached results refresh when the database file changes.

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
| M2 | PGN parsing + DuckDB ETL | done |
| M3 | Descriptive stats + first dashboard page | done |
| M4 | Stockfish analysis | pending |
| M5 | Engine-based stats + pattern tags | pending |
| M6 | Full dashboard | pending |
| M7 | Claude coach | pending |
| M8 | Knowledge base (RAG) | pending |
| M9 | Automated updates + reports | pending |
