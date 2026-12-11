# ChessCoach

[![CI](https://github.com/KevinSeyranoglu/ChessCoach/actions/workflows/ci.yml/badge.svg)](https://github.com/KevinSeyranoglu/ChessCoach/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A personal chess coach built on your own games.** ChessCoach downloads every game you
have played on Chess.com, analyses each move with Stockfish, finds the mistakes that
cost you the most, and turns them into training: games against an opponent that plays
like your real opponents, with a coach that explains every bad move in plain words.

![The coach explaining a blunder during a training game](docs/images/play-coach.gif)

*A training game: the blunder check stops 2.Ba6??, explains why without giving away the
better move, and after the move is played the coach shows the reason, the better line,
a habit to build, how often this mistake costs the player in real games, and a passage
from the chess literature with its citation. No AI is involved in any of it.*

## What it does

- **Collects and stores** your full Chess.com history (10,765 games here) incrementally,
  keeping the raw API responses as the source of truth and loading them into DuckDB.
- **Analyses** every position with Stockfish (570k positions, ~4 h on 24 cores, cached
  so it is never redone) and classifies every move with Lichess's win-probability model.
- **Diagnoses** what kind of mistakes you make, with nine board-checkable patterns
  (hung piece, allowed fork, missed mate, …) measured against your opponents at the
  same rating as the baseline.
- **Dashboard** of ten pages: results vs. Elo expectation, openings, mistakes, engine
  accuracy, time management, opponents, progress, a game explorer, the Play page and
  an AI coach page.
- **Trains** you: play against an opponent that copies the move-quality mix of real
  players at a chosen rating (your own opponents, or Lichess players up to 2399), or
  strength-limited Stockfish, with a blunder check, hints and a coach at the board.
- **AI coach** (optional): Claude answers questions with 19 tools over your data, may
  quote chess books only word for word, and keeps memory of its recommendations.
- **Runs itself**: a daily systemd timer syncs new games, analyses them and writes
  weekly and monthly reports with statistically tested trends.

| Overview | Mistake patterns |
|---|---|
| ![Overview page](docs/images/overview.png) | ![Mistakes page](docs/images/mistakes.png) |
| **Engine analysis** | **Game explorer** |
| ![Engine analysis page](docs/images/engine.png) | ![Game explorer replaying a game](docs/images/explorer.png) |
| **Openings** | **Progress** |
| ![Openings page](docs/images/openings.png) | ![Progress page](docs/images/progress.png) |

## How it works

```mermaid
flowchart LR
    A[Chess.com API] -->|sync: ETag, SHA-256| B[(raw JSON)]
    B -->|ingest| C[(DuckDB: games, moves, positions)]
    C -->|analyze: parallel Stockfish| D[(engine cache)]
    D -->|derive: SQL| E[move analysis, pattern tags, accuracy]
    E --> F[Dashboard]
    E --> G[Weekly / monthly reports]
    E --> H[Claude coach: API or MCP]
    E --> P[Play: training games]
    K[Gutenberg books, Wikipedia] -->|BM25 index| L[(knowledge base)]
    L --> H
    L --> P
    M[Lichess open database] -->|lichess-styles| P
```

About 12,000 lines of Python in `src/chesscoach/` (collect, pgn, db, engine, patterns,
stats, dashboard, play, coach, knowledge, reports, pipeline) and 265 tests.

## Design decisions worth a look

- **Raw data is the source of truth.** API responses are stored byte for byte; the
  database can be rebuilt from them in seconds, and order-independent table
  fingerprints prove an incremental build equals a full rebuild.
- **Deterministic engine analysis.** Each worker runs Stockfish with one thread, a fixed
  node budget and a cleared hash, so the same settings always give the same evaluation;
  parallelism comes from many workers. Evaluations are cached by position, so a position
  reached in many games, or later in Lichess games, is analysed once.
- **Explanations you can check on the board.** Mistake tags and the coach's sentences
  are computed from three moves (played, best, the opponent's best reply), never from a
  language model's guess.
- **No invented quotations.** Book passages are retrieved with BM25 and verified
  character for character before they are shown; the API coach's answers are checked
  automatically.
- **The right baseline.** Every weakness is compared with the opponents in the same
  games, who were paired at the player's rating, so "you blunder a lot" becomes "you
  hang pieces 17% more often than players at your level".
- **Measured, not assumed.** Validation found that Chess.com's per-game rating is the
  rating *after* the game (pre-game ratings are reconstructed), that game accuracy
  matches Lichess's formula and predicts winners better than Chess.com's own, and that
  the training opponent's "1300" setting was really built from ~1085 players, which led
  to offering only ratings the data covers.
- **Safe AI tooling.** The coach's database is read-only; model-written SQL is limited to
  one SELECT with file and network access disabled.

Built with AI pair programming (Claude Code); commits note this with a co-author line.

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
.venv/bin/chesscoach analyze         # Stockfish analysis (resumable, newest games first)
.venv/bin/chesscoach analyze --games 200   # only the 200 most recent games
.venv/bin/chesscoach analyze --deep  # re-analyse critical moments with deep_nodes
.venv/bin/chesscoach profile         # engine-based playing profile (accuracy, errors, patterns)
.venv/bin/chesscoach profile -t blitz --since 2026-06-01 --color black
.venv/bin/chesscoach coach ask "Why do I lose so many blitz games on time?"
.venv/bin/chesscoach coach review latest   # or a game id from the Game explorer
.venv/bin/chesscoach coach weaknesses      # ranked by frequency and impact
.venv/bin/chesscoach coach plan --weeks 4 --goal 1000
.venv/bin/chesscoach coach chat            # conversation; keeps context until you exit
.venv/bin/chesscoach coach history         # past sessions
.venv/bin/chesscoach coach recs            # saved training recommendations (--done ID)
.venv/bin/chesscoach coach mcp             # serve the coach's tools over MCP (no API key)
.venv/bin/chesscoach kb fetch              # download the knowledge-base sources (once)
.venv/bin/chesscoach kb build              # index them into data/knowledge/kb.sqlite
.venv/bin/chesscoach kb search "opposition king pawn"
.venv/bin/chesscoach kb verify "exact words to check"
.venv/bin/chesscoach kb sources            # every source with its licence and status
.venv/bin/chesscoach lichess-styles        # Lichess players' style per rating band (once, ~45 min)
.venv/bin/chesscoach opponent-status       # which opponents were banned for fair play (once, ~45 min)
.venv/bin/chesscoach update                # sync + ingest + analyse new games + reports
.venv/bin/chesscoach report week           # or last-week, month, last-month, 2026-11 (--print)
.venv/bin/chesscoach coach report week     # the coach goes through a report (API)
.venv/bin/chesscoach schedule show         # the daily systemd timer, without installing it
.venv/bin/chesscoach schedule install --at 07:00   # then: schedule status / schedule remove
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
data/lichess/                      Lichess sample, styles.json (chesscoach lichess-styles)
data/play/                         PGNs of training games
```

## Engine analysis

`chesscoach analyze` evaluates every position of your standard games with Stockfish and
classifies each move. Only finished games are analysed (the archive API never returns
games in progress).

- **Cache.** Evaluations live in `data/engine_cache.duckdb`, keyed by position (Zobrist)
  and engine settings, so a position reached in many games is analysed once and
  `rebuild` never discards engine work. Changing the engine or the budget starts a
  separate set of evaluations rather than mixing them.
- **Determinism.** Each worker runs one Stockfish with `Threads=1`, a fixed node budget
  (`[engine].nodes`) and the hash cleared before every position, so the same settings
  reproduce the same evaluations. Parallelism comes from many workers
  (`[engine].workers`, default CPUs − 2). Runs are resumable; Ctrl-C keeps progress.
- **Perspective.** Scores are stored as UCI reports them, from the side to move's point
  of view (`mate = 0`: side to move is checkmated). A move is judged from the mover's
  side: *before* = eval of the position before it, *after* = negated eval of the
  position after it.
- **Classification** uses lost win probability (Lichess logistic model, centipawns
  clamped to ±1000, mates → 100% / 0%): best = engine's top move or any checkmate; otherwise excellent
  ≤ 2, good ≤ 5, inaccuracy ≤ 10, mistake ≤ 20, blunder > 20 percentage points
  (configurable under `[classification]`). Per-move accuracy uses the Lichess curve,
  including its +1 "uncertainty bonus".
- **Tables** (main DB, re-derived after every analysis and ingest):
  `move_analysis` — per move: win% before/after, win% and centipawn loss, accuracy,
  classification, best move and line, `best_margin` (gap to the second-best move: a
  large gap means an only move), the opponent's best reply (`reply_move`), mate
  before/after, `missed_mate`.
  `critical_moments` — up to 5 per game: missed mates, blunders and mistakes ranked by
  win probability lost, with `lost_the_lead`, `only_move` and the deep line when
  `--deep` has been run. Only games whose every position is evaluated are included.

Validation on real games (Stockfish 17.1, 300k nodes, 3 lines): hand-checked blunders
and missed mates are correct. Throughput on an i7-14700K is ~43 positions/s with 24
workers (all 10.7k games, 570k positions: about 4 h in total).

## Playing profile and mistake patterns

Built automatically after every derivation (`patterns/`), read by `chesscoach profile`
(`stats/profile.py`) and later by the dashboard and the coach.

- **Game accuracy** (`game_accuracy` table) follows Lichess's `AccuracyPercent.gameAccuracy`
  line for line (checked against the lila / scalalib source): the mean of a
  volatility-weighted mean (weights = std of win% over a sliding window, clamped
  0.5–12) and a harmonic mean of move accuracies, starting from the engine's eval of
  the start position. A plain per-move mean reads ~14 points higher (86.5 vs 72.0).
- **Mistake tags** (`move_tags`; the primary tag is `tag_rank = 1`) explain what kind of
  error each inaccuracy, mistake or blunder was — for both players — from three moves:
  the move played, the engine's best move and the opponent's best reply.
  `missed_mate`, `allowed_mate`, `hung_piece`, `losing_exchange`, `allowed_fork`,
  `missed_material`, `missed_tactic`, `tactical_other`, `quiet_mistake` (definitions in
  `patterns/tags.py` and at the end of `chesscoach profile`). Material tags are net: a
  hung or missed piece counts only if worth more than what the played move captured.
  Tagging is incremental (only untagged moves) and parallel: ~2 s for 156k moves.
- **`move_facts`** view: `move_analysis` + piece, capture/check, clock before the move
  and its share of base time, tags.
- **Me vs opponents.** Every profile measure is shown for the opponents in the same
  games too; they were paired at my rating, so they are the baseline. `weaknesses`
  ranks tags by win% lost per game and reports `vs_opponents` (my rate ÷ theirs) and
  `decided_losses` (lost games whose worst move had that tag).

Validation:
- Game accuracy picks the winner of decisive games 91.2% of the time vs Chess.com's
  own accuracy 88.2% on the same 2,371 games. Average 72.1 vs Chess.com's 68.5;
  correlation r = 0.72 (Chess.com's CAPS2 is a different, unpublished formula; per-game
  ACPL correlates with it at r = −0.87).
- A hand-computed example (one blunder in 40 plies → 69.23) is a unit test.
- Tags were hand-checked on sampled positions from these games (the cases are unit
  tests); one false positive found that way (recapturing a queen with the "wrong"
  piece counted as missed material) led to the net-material rule.
- `rebuild` reproduces `game_accuracy`, `move_tags` and `move_analysis` bit-for-bit.

Caveats: think-time numbers are correlational (hard positions take longer *and* go
wrong more often), and tags are board facts, not full explanations — `tactical_other`
remains the largest bucket.

## Dashboard

`chesscoach dashboard` starts a Streamlit app. Filters in the sidebar (period, time
control, colour, opponent pre-game rating, opening, rated-only) apply to every chart.

Pages (`dashboard/views/`):

| Page | What it answers |
|---|---|
| **Overview** | Score vs. Elo expectation (95% interval), rating progression, score vs. opponent strength, results by time control and colour, how games end, month by month. |
| **Openings** | Opening quality vs. outcome: your win% after move 10 against your score vs. expected, so "the opening leaves me worse" separates from "I lose good positions later"; repertoire table; drill-down to named variations with intervals. |
| **Mistakes** | Blunders / mistakes / inaccuracies per game vs. opponents; mistake patterns ranked by win% lost per game, with rate vs. opponents and decided losses; errors by phase; converting / saving positions; recent examples of each pattern, linked to the explorer. |
| **Engine analysis** | Game accuracy and ACPL vs. opponents, move-quality distribution, accuracy distribution, accuracy by time control and result; any recent game's evaluation graph with its errors. |
| **Time management** | How often each side falls under 10% of the clock and what it costs; median clock left by move number; error rate by clock left and by thinking time. |
| **Opponents** | Results by opponent rating band against the Elo curve, accuracies per band; opponents Chess.com later closed for fair play (your score and rating against them, their accuracy against the norm for their rating); most-played opponents linked to their games. |
| **Progress** | Last N games vs. the N before (score, accuracy, blunders, time trouble); rolling-100-game accuracy (with opponents as baseline), blunders and time trouble; monthly table. |
| **Game explorer** | Search by opponent or opening, filter by result; replay a game on a board (last move highlighted, optional engine best-move arrow), evaluation graph with errors marked, per-move class, pattern tags, engine line and clock. Links: `explorer?game=<id>` and `explorer?q=<text>`. |
| **Play** | Training games against an opponent that plays like your real opponents, like Lichess players of a chosen rating, or as strength-limited Stockfish; blunder check, hints, take-back, Chess.com-style move navigation, and a coach that explains every bad move (see below). |

Charts follow the data-viz palette: time controls keep fixed colours, win/draw/loss and
move quality (best → blunder) use a blue/grey/red diverging scale validated per theme,
and "you vs. opponents" is blue vs. neutral grey. Engine-based pages need
`chesscoach analyze`; they say so if it has not run.

Statistical conventions (`stats/`):

- Analysis excludes aborted games and non-standard variants.
- Scores count a draw as half a point; intervals are 95% Wilson intervals on the score.
- "Vs. expected" = actual score − Elo expected score, in percentage points.
- Rating-difference buckets are 10 points wide, clamped at < −40 / ≥ +40, because
  Chess.com pairs closely (~96% of games are within ±35 points).
- The dashboard opens short-lived read-only connections, so `ingest` can update the
  database while it is running; cached results refresh when the database file changes.

## Training games (Play page)

`play/` runs games on a click-to-move board (`dashboard/components/chessboard`, no
external libraries). Three kinds of opponent:

| Opponent | Range | How it picks moves |
|---|---|---|
| **My opponents** | Chess.com ratings your data covers (here 250–1150) | Copies the move-quality mix (best … blunder, per phase) of your real opponents within ±75 of the rating, and in known positions plays what they actually played there |
| **Lichess players** | Lichess 1200–2399, 100-point bands | The same method, measured on Lichess players (`chesscoach lichess-styles`) |
| **Stockfish** | 1320–3190 | Stockfish's own `UCI_Elo` limit: engine-like mistakes, not human ones |

- **Human-like play.** Each turn the full engine evaluates every legal move, sorts them
  into quality classes, draws a class and plays a move from it. Class weights are
  calibrated by iterative proportional fitting so that, given which classes real
  positions offer, the opponent's mix matches the target style (`play/core.py`).
- **Honest ratings.** A rating is offered only where at least 5,000 measured moves lie
  within ±75 of it; before this rule the "1300" setting was quietly built from players
  averaging ~1085.
- **Lichess styles** (`play/lichess.py`). Streams the start of one monthly file of the
  Lichess open database (CC0; 64 MB of a ~30 GB month), samples 200 players per band
  from rated blitz and rapid games (no bots, abandoned or very short games), analyses
  them with the same engine settings and arithmetic as your own games (positions shared
  with your eval cache are not re-analysed), and stores per-band move-quality counts
  and an opening book in `data/lichess/styles.json`, with the sampled games kept for
  provenance. Blunders fall from 5.5% of moves at 1200 to 2.6% at 2300. Ratings stay
  on the Lichess scale, which runs higher than Chess.com's at club level.

### The coach at the board

After every inaccuracy, mistake or blunder the page explains the move, with no AI
involved (`play/explain.py`):

- **why** — the primary mistake tag turned into a concrete sentence from the played
  move, the best move and the opponent's best reply ("Ba6 puts your bishop on a6 where
  bxa6 wins it, and nothing defends it");
- **better** — the engine's move and line;
- **principle** — opening and positional rules the move broke, each a plain board test
  (queen out before the minor pieces, flank pawns in the opening, king uncastled after
  move 10, pawn moves in front of the castled king, knight on the rim);
- **habit** — the thinking routine that prevents this kind of error;
- **your games** — how often the same pattern costs you in your real games and how
  that compares with your opponents;
- **from the books** — a passage on the theme (Capablanca, Staunton, Wikipedia). Each
  theme is tied to a hand-picked sentence, shown only after `verify_quote` finds it
  word for word, with its citation; a test checks every one against the index.

The blunder check's "Why?" uses the same sentences but never reveals the better move.
Explanations also go into the game review, the saved PGN and coaching memory. With an
API key, "Ask the coach for more" sends the move to the Claude coach.

## AI coach

Two ways to run the coach, with the same tools, rules and memory:

1. **Through Claude Code or Claude Desktop — no API key.** The project's `.mcp.json`
   registers `chesscoach coach mcp`, an MCP server exposing the coach's tools (plus
   `log_session`) with the coaching rules as its instructions. Open Claude Code in this
   folder, approve the `chesscoach` server once, and ask in plain words ("review my
   latest game", "what are my three biggest weaknesses?"), or use the prompts
   `/mcp__chesscoach__review`, `/mcp__chesscoach__weaknesses` and
   `/mcp__chesscoach__plan`. Usage counts against your Claude subscription; nothing is
   billed per call. Headless: `claude -p "what should I work on this week?"` from this
   folder. Claude Desktop: add the same `command`/`args` to its MCP configuration.
2. **Through the Anthropic API** — `chesscoach coach ...` and the dashboard's **Coach**
   page (default model `claude-opus-5-5`, configurable under `[coach]`). Needs
   `ANTHROPIC_API_KEY` (copy `.env.example` to `.env`, or export it, or `ant auth
   login`). Each answer prints its token use and approximate cost. Needed for anything
   that must run unattended (M9 reports).

How it works (`coach/`):

- **Tools, not a data dump.** Claude gets 18 tools (`coach/tools.py`) and decides what
  to look up: overview, weaknesses, time management, openings (and variations),
  opponents, progress (last N vs previous N), game list, one game move by move, pattern
  examples, training positions from your own errors, Stockfish on any position (with a
  computed board description), read-only SQL, knowledge-base search, opening reference,
  quote checking, coaching history, and saving / updating recommendations. Every lookup
  is shown as it happens.
- **Grounded.** The system prompt requires numbers and sample sizes from tool results,
  compares you with your opponents as the baseline, forbids invented variations (engine
  lines come from the cache or `analyze_position`), and allows quoting or attributing
  something to a source only when a knowledge-base search returned it (see Knowledge
  base).
- **Safe by construction.** The analytics database is opened read-only; model-written SQL
  must be a single SELECT/WITH, runs with external file/network access disabled and the
  configuration locked, and returns at most 200 rows. Tool inputs are validated and bad
  ones come back to Claude as error results. The only writes go to coaching memory.
- **Memory.** Sessions (question, answer, tool calls, tokens; via MCP, the summary the
  client logs with `log_session`) and recommendations (focus
  area, details, the evidence behind them, open / done / dropped) are stored in
  `data/coach.duckdb`, separate from the rebuildable database. The coach reads them back
  before planning, so it follows up instead of repeating itself.
- **API usage.** Manual tool-use loop (`coach/agent.py`), streamed, adaptive thinking with
  explicit `effort`, prompt caching on the fixed system prompt + tools (the date goes in
  the message so the prefix never changes), server-side refusal fallback, a tool-round
  budget after which Claude must answer with what it has, IPv4 binding when
  `ipv4_only` is set, and typed API errors turned into readable messages.

Tests drive the MCP server through an in-process MCP client, and the API loop with a
scripted client (no API calls): request settings, tool
round trips, parallel calls, bad input, refusals, truncated tool calls, the tool budget,
API errors, SQL sandboxing and memory.

## Knowledge base

The coach can back its explanations with real sources, and only with those
(`knowledge/`). Sources are declared, with their licence and the evidence for it, in
`src/chesscoach/knowledge/sources.toml`:

| Source | Licence | In the index |
|---|---|---|
| Capablanca, *Chess Fundamentals* (1921 text, 1934 printing), Project Gutenberg | Public domain (US: Gutenberg-cleared; author died 1942) | 280 passages |
| Staunton, *The Blue Book of Chess* (1910 revised edition), Project Gutenberg | Public domain | 646 passages |
| 61 Wikipedia chess articles (tactics, strategy, endgames, your openings) | CC BY-SA 4.0, URL and revision id kept | 1,003 passages |
| Lichess `chess-openings` (ECO, name, moves) | CC0 | 3,865 opening lines |
| Edward Lasker, *Chess Strategy* / *Chess and Checkers* | Public domain in the US only | listed, disabled |

Only sources that are free to use worldwide are enabled; the two US-only books can be
switched on in `sources.toml` where they are public domain.

- **Provenance.** `kb fetch` stores files exactly as received in `data/knowledge/raw`
  and records URL, retrieval time, size and SHA-256 (plus Wikipedia page and revision
  ids) in `data/knowledge/manifest.json`. It is polite and resumable (1 request/s,
  honours `Retry-After`, skips files it already has).
- **Passages.** Books are split along their own structure (part › chapter › section ›
  example) and Wikipedia along article sections; passages of about 220 words never cross
  a section. Text is verbatim except for removed Gutenberg marks (page numbers, italics
  underscores, illustration placeholders, ASCII diagrams). Reference lists and
  Wikipedia "Quotations" sections are left out, the latter because second-hand quotes
  invite misattribution.
- **Retrieval.** SQLite FTS5 with BM25 over text, section path and title: local,
  deterministic, no embedding model or API. Claude forms the keyword queries.
- **No invented quotes.** The coach may quote only passages a search returned and must
  cite them by `cite_as` (author, title, year, location, or the Wikipedia URL and
  licence). `verify_quote` checks wording character for character (case, quote marks
  and spacing aside; `...` may elide words, order enforced). With the API coach every
  quotation of six or more words in an answer is checked automatically, and any that
  are not in the index are flagged under the answer.
- **Caveat.** The old books use descriptive notation (P-K4, Kt) and 19th/early-20th
  century opening theory; the coach is told to translate carefully and say so.

Tools added to the coach: `search_knowledge`, `get_opening_reference`, `verify_quote`
(19 tools via MCP, including `log_session`).

## Automatic updates and reports

`chesscoach update` runs the whole loop (`pipeline/update.py`): **sync** new Chess.com
archives → **ingest** changed months → **fairplay** (check new opponents' accounts, and
re-check last month's open ones weekly, since bans come later) → **analyse** positions not yet evaluated (normally
just the new games; this also refreshes move analysis, accuracy and tags) → **reports**.
On the real data a day's games take about 30 s. Steps are isolated: if Chess.com is
unreachable the rest still runs, and a failure is reported (exit code 1) rather than
hidden. A lock file stops a scheduled run and a manual one from overlapping (exit 3).

**Reports** (`reports/2026-W50.md`, `reports/2026-12.md`; `reports/build.py`) are plain
Markdown built from the database alone, so they need no API:

- results, score vs. rating expectation (with a 95% interval) and rating change;
- engine measures (accuracy, ACPL, blunders and errors per game, score, time trouble)
  against the **previous 90 days**;
- **emerging weaknesses and improvements**: mistake patterns whose rate changed, tested
  with an exact Poisson test against the baseline rate (flagged only if p < 0.05, the
  rate changed by 25% or more and there are 5+ occurrences); the costliest patterns;
- openings of the period, with ⚠ on 5+ games at 35% or less;
- **follow-up on coaching recommendations**: for each open recommendation, the matching
  measure since it was made vs. the 90 days before (blunders per game for tactics, time
  trouble for time management, accuracy otherwise);
- five puzzles from the period's own mistakes (one per game), solutions at the end.

Means are compared with Welch tests and shares with two-proportion tests
(`stats/trends.py`); with fewer than 10 analysed games nothing is flagged. Each
`update` rewrites the current week's and month's reports and finalises the previous
ones once, after they end.

**The coach reads reports too**: `get_report` tool, `/mcp__chesscoach__report` in
Claude Code (no API key) or `chesscoach coach report` with the API. It explains what
changed, looks at the games behind it and sets priorities for the next week.

**Scheduling.** `chesscoach schedule install` writes a systemd *user* service and timer
(no root) that run `chesscoach update --notify` daily at low CPU and I/O priority;
`Persistent=true` catches up after the computer was off. `--notify` shows a desktop
notification with the week's headline. `schedule show` prints the units first;
`schedule remove` undoes it.

## Development

```bash
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy
```

GitHub Actions runs the same three checks on every push (`.github/workflows/ci.yml`),
with Stockfish installed so the engine tests run too.

## License

MIT, see [LICENSE](LICENSE). Data sources keep their own licences: Lichess games are
CC0, Wikipedia passages CC BY-SA 4.0, and the books are public domain; none of them is
stored in this repository.

## Status

| Milestone | Scope | State |
|---|---|---|
| M0 | Scaffold, config, logging, CLI, tests | done |
| M1 | Chess.com collection | done |
| M2 | PGN parsing + DuckDB ETL | done |
| M3 | Descriptive stats + first dashboard page | done |
| M4 | Stockfish analysis | done |
| M5 | Engine-based stats + pattern tags | done |
| M6 | Full dashboard (8 pages) | done |
| M7 | Claude coach (API + MCP for Claude Code) | done |
| M8 | Knowledge base (RAG) | done |
| M9 | Automated updates + reports | done |
| M10 | Play page: human-like training opponent | done |
| M11 | Opponent choice (Lichess styles, Stockfish) + coach at the board | done |
