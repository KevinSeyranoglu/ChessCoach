-- Analytical schema. Everything here is rebuildable from data/raw (see `chesscoach rebuild`).
-- Times are UTC. "my"/"opp" columns are from the configured player's perspective.
--
-- DuckDB is columnar: range filters (dates, ratings) are served by per-block min/max
-- zone maps, which work best when rows are inserted in time order — ingest sorts by
-- end_time. Explicit indexes exist only as primary keys (point lookups + integrity).

CREATE TABLE IF NOT EXISTS meta (
    key   VARCHAR PRIMARY KEY,
    value VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS games (
    game_id        VARCHAR PRIMARY KEY,         -- Chess.com uuid
    url            VARCHAR NOT NULL,
    source_month   VARCHAR NOT NULL,            -- archive key YYYY-MM (US Pacific bucket)
    start_time     TIMESTAMP,
    end_time       TIMESTAMP NOT NULL,
    duration_s     INTEGER,
    time_class     VARCHAR NOT NULL,            -- bullet | blitz | rapid | daily
    time_control   VARCHAR NOT NULL,            -- raw, e.g. '180', '120+1', '1/86400'
    base_s         INTEGER,                     -- NULL for daily
    inc_s          INTEGER,
    rated          BOOLEAN NOT NULL,
    rules          VARCHAR NOT NULL,            -- chess | chess960 | oddschess | ...
    is_standard    BOOLEAN NOT NULL,            -- standard chess from the normal start position
    white          VARCHAR NOT NULL,
    black          VARCHAR NOT NULL,
    white_elo      SMALLINT,
    black_elo      SMALLINT,
    white_result   VARCHAR NOT NULL,            -- Chess.com per-player result code
    black_result   VARCHAR NOT NULL,
    result         VARCHAR NOT NULL,            -- PGN: 1-0 | 0-1 | 1/2-1/2 | *
    termination    VARCHAR,                     -- PGN Termination text
    end_reason     VARCHAR NOT NULL,            -- checkmated | resigned | timeout | stalemate | ...
    my_color       VARCHAR NOT NULL CHECK (my_color IN ('white', 'black')),
    my_outcome     VARCHAR NOT NULL CHECK (my_outcome IN ('win', 'draw', 'loss', 'aborted')),
    my_score       DOUBLE,                      -- 1 / 0.5 / 0; NULL when aborted
    my_elo         SMALLINT,
    opp_elo        SMALLINT,
    opponent       VARCHAR NOT NULL,
    my_accuracy    DOUBLE,                      -- Chess.com accuracy, when they computed it
    opp_accuracy   DOUBLE,
    eco            VARCHAR,
    opening_name   VARCHAR,
    opening_family VARCHAR,
    eco_url        VARCHAR,
    initial_fen    VARCHAR,                     -- set for Chess960 / odds games
    ply_count      SMALLINT NOT NULL,
    pgn            VARCHAR NOT NULL             -- original PGN, verbatim
);

CREATE TABLE IF NOT EXISTS moves (
    game_id          VARCHAR NOT NULL,
    ply              SMALLINT NOT NULL,         -- 1-based half-move number
    color            VARCHAR NOT NULL,          -- side that moved
    is_mine          BOOLEAN NOT NULL,
    san              VARCHAR NOT NULL,
    uci              VARCHAR NOT NULL,
    piece            VARCHAR NOT NULL,          -- P N B R Q K
    is_capture       BOOLEAN NOT NULL,
    is_check         BOOLEAN NOT NULL,
    is_castle        BOOLEAN NOT NULL,
    promotion        VARCHAR,
    position_before  UBIGINT NOT NULL,          -- positions.position_key
    position_after   UBIGINT NOT NULL,
    clock_s          DOUBLE,                    -- mover's clock after the move
    time_spent_s     DOUBLE,                    -- includes the increment earned
    phase            VARCHAR NOT NULL,          -- opening | middlegame | endgame (after the move)
    material_balance SMALLINT NOT NULL,         -- White minus Black in pawns, after the move
    PRIMARY KEY (game_id, ply)
);

CREATE TABLE IF NOT EXISTS positions (
    position_key UBIGINT PRIMARY KEY,          -- Polyglot Zobrist hash
    epd          VARCHAR NOT NULL              -- FEN without move counters
);

CREATE TABLE IF NOT EXISTS ingest_log (
    source_month VARCHAR PRIMARY KEY,
    sha256       VARCHAR NOT NULL,              -- of the raw file that was loaded
    raw_games    INTEGER NOT NULL,
    loaded_games INTEGER NOT NULL,
    errors       INTEGER NOT NULL,
    ingested_at  TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS ingest_errors (
    source_month VARCHAR NOT NULL,
    game_id      VARCHAR,
    error        VARCHAR NOT NULL
);

CREATE OR REPLACE VIEW players AS
SELECT
    opponent                       AS username,
    count(*)                       AS games,
    min(end_time)                  AS first_played,
    max(end_time)                  AS last_played,
    arg_max(opp_elo, end_time)     AS last_elo,
    avg(my_score)                  AS my_avg_score
FROM games
GROUP BY opponent;

CREATE OR REPLACE VIEW openings AS
SELECT
    eco,
    opening_family,
    opening_name,
    count(*)                                   AS games,
    count(*) FILTER (WHERE my_color = 'white') AS as_white,
    count(*) FILTER (WHERE my_color = 'black') AS as_black,
    avg(my_score)                              AS my_avg_score
FROM games
WHERE is_standard
GROUP BY ALL;

-- Analysis-ready game rows. Chess.com reports each player's rating *after* the game
-- (verified: rating deltas follow the game's own result 100% of the time). Pre-game
-- ratings are therefore reconstructed: mine from my rating change since the previous
-- rated game in the same pool; the opponent's by assuming the change was zero-sum.
CREATE OR REPLACE VIEW game_facts AS
WITH rating_steps AS (
    SELECT
        game_id,
        my_elo - lag(my_elo) OVER (
            PARTITION BY rules, time_class ORDER BY end_time, game_id
        ) AS rating_change
    FROM games
    WHERE rated
)
SELECT
    g.*,
    r.rating_change,
    g.my_elo - coalesce(r.rating_change, 0)  AS my_pre_elo,
    g.opp_elo + coalesce(r.rating_change, 0) AS opp_pre_elo,
    opp_pre_elo - my_pre_elo                 AS rating_diff,     -- positive = stronger opponent
    1.0 / (1.0 + pow(10.0, rating_diff / 400.0)) AS expected_score,
    (g.ply_count + 1) // 2                   AS move_count,
    date_trunc('month', g.end_time)          AS month
FROM games g
LEFT JOIN rating_steps r USING (game_id);
