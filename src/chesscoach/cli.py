"""Command-line entry point: `chesscoach <command>`.

Pipeline commands (sync, ingest, analyze, ...) are added milestone by milestone.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any

import typer

from chesscoach import __version__
from chesscoach.collect import fair_play
from chesscoach.collect.client import ChessComClient, ChessComError
from chesscoach.collect.sync import MonthStatus, sync_games
from chesscoach.config import CONFIG_ENV, Config, ConfigError, load_config, parse_month
from chesscoach.db import connect
from chesscoach.db.checks import fingerprint, run_checks
from chesscoach.db.ingest import IngestError, IngestReport, ingest
from chesscoach.engine.derive import derive_analysis
from chesscoach.engine.runner import EngineError, run_analysis
from chesscoach.logging_setup import configure_logging
from chesscoach.patterns.tags import TAGS
from chesscoach.stats import profile as prof
from chesscoach.stats.filters import GameFilter

app = typer.Typer(
    help="Personal chess analytics and AI coaching.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Config file (default: ./config.toml if present)."),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
) -> None:
    try:
        cfg = load_config(config)
    except ConfigError as exc:
        typer.echo(f"Configuration error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    configure_logging("DEBUG" if verbose else cfg.logging.level, cfg.logging.file)
    ctx.obj = cfg


@app.command()
def version() -> None:
    """Print the chesscoach version."""
    typer.echo(__version__)


@app.command("show-config")
def show_config(ctx: typer.Context) -> None:
    """Print the resolved configuration and check that Stockfish can be found."""
    cfg: Config = ctx.obj
    typer.echo(f"# source: {cfg.source or '(defaults, no config.toml found)'}")
    for section in ("chesscom", "paths", "engine", "classification", "coach", "logging"):
        typer.echo(f"\n[{section}]")
        for key, value in dataclasses.asdict(getattr(cfg, section)).items():
            typer.echo(f"{key} = {_display(value)}")

    typer.echo("\n# derived")
    typer.echo(f"raw_dir = {cfg.paths.raw_dir}")
    typer.echo(f"db_path = {cfg.paths.db_path}")
    typer.echo(f"engine_cache_path = {cfg.paths.engine_cache_path}")
    typer.echo(f"engine_workers = {cfg.engine.effective_workers}")
    stockfish = shutil.which(cfg.engine.path)
    typer.echo(f"stockfish = {stockfish or 'NOT FOUND (needed from M4)'}")


@app.command()
def sync(
    ctx: typer.Context,
    from_month: Annotated[
        str | None, typer.Option("--from", help="First month, YYYY-MM (overrides config).")
    ] = None,
    to_month: Annotated[
        str | None, typer.Option("--to", help="Last month, YYYY-MM (overrides config).")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-download every month in range.")
    ] = False,
) -> None:
    """Download new or changed monthly game archives from Chess.com."""
    cfg: Config = ctx.obj
    try:
        chesscom = cfg.chesscom
        if from_month:
            chesscom = dataclasses.replace(chesscom, start_month=parse_month(from_month, "--from"))
        if to_month:
            chesscom = dataclasses.replace(chesscom, end_month=parse_month(to_month, "--to"))
        if (
            chesscom.start_month
            and chesscom.end_month
            and chesscom.start_month > chesscom.end_month
        ):
            raise ConfigError("start month must not be after end month")
        cfg = dataclasses.replace(cfg, chesscom=chesscom)
        report = sync_games(cfg, ChessComClient(chesscom), force=force)
    except ConfigError as exc:
        typer.echo(f"Configuration error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except ChessComError as exc:
        typer.echo(f"Sync failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Synced {report.username}: {len(report.outcomes)} month(s) in range")
    typer.echo(
        f"  downloaded {report.count(MonthStatus.DOWNLOADED):>4}  ({report.games_downloaded} games)"
    )
    for status in (MonthStatus.UNCHANGED, MonthStatus.SKIPPED, MonthStatus.FAILED):
        typer.echo(f"  {status.value:<10} {report.count(status):>4}")
    for outcome in report.failed:
        typer.echo(f"  ! {outcome.key}: {outcome.error}", err=True)
    if report.failed:
        raise typer.Exit(code=1)


WorkersOption = Annotated[
    int | None, typer.Option("--workers", min=1, help="Parser processes (default: all CPUs).")
]


@app.command("ingest")
def ingest_cmd(ctx: typer.Context, workers: WorkersOption = None) -> None:
    """Load new or changed raw months into the DuckDB database."""
    _run_ingest(ctx.obj, rebuild=False, workers=workers)


@app.command()
def rebuild(ctx: typer.Context, workers: WorkersOption = None) -> None:
    """Drop the database tables and reload everything from the raw archives."""
    _run_ingest(ctx.obj, rebuild=True, workers=workers)


@app.command()
def check(ctx: typer.Context) -> None:
    """Run database integrity checks and print table fingerprints."""
    cfg: Config = ctx.obj
    if not cfg.paths.db_path.exists():
        typer.echo("No database yet; run `chesscoach ingest` first.", err=True)
        raise typer.Exit(code=1)
    try:
        with connect(cfg.paths.db_path, read_only=True) as con:
            results = run_checks(con, cfg)
            prints = fingerprint(con)
    except ConfigError as exc:
        typer.echo(f"Configuration error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    for result in results:
        typer.echo(f"{'OK  ' if result.ok else 'FAIL'}  {result.name:<26} {result.detail}")
    typer.echo("\n# fingerprints (rows, content hash)")
    for table, (rows, digest) in prints.items():
        typer.echo(f"{table:<10} {rows:>9}  {digest:016x}")
    if not all(r.ok for r in results):
        raise typer.Exit(code=1)


@app.command()
def dashboard(
    ctx: typer.Context,
    port: Annotated[int, typer.Option(help="Port to serve on.")] = 8501,
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="Don't open a browser window.")
    ] = False,
) -> None:
    """Open the analytics dashboard (Streamlit)."""
    cfg: Config = ctx.obj
    script = Path(__file__).parent / "dashboard" / "app.py"
    env = dict(os.environ)
    if cfg.source is not None:
        env[CONFIG_ENV] = str(cfg.source)
    # Always headless: otherwise Streamlit's first run stops at an email prompt in the
    # terminal and the page never loads. The browser is opened here instead.
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    proc = subprocess.Popen(cmd, env=env)
    try:
        if not no_browser and _wait_for_port(port, proc):
            webbrowser.open(f"http://localhost:{port}")
        code = proc.wait()
    except KeyboardInterrupt:  # Ctrl-C reaches Streamlit too; let it shut down
        code = proc.wait()
    raise typer.Exit(code=code)


def _wait_for_port(port: int, proc: subprocess.Popen[bytes], timeout_s: float = 60.0) -> bool:
    """True once the server accepts connections; False if it exits or takes too long."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.3)
    return False


def _run_ingest(cfg: Config, *, rebuild: bool, workers: int | None) -> None:
    try:
        report: IngestReport = ingest(cfg, rebuild=rebuild, workers=workers)
    except ConfigError as exc:
        typer.echo(f"Configuration error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except IngestError as exc:
        typer.echo(f"Ingest failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"{'Rebuilt' if rebuild else 'Ingested'} {len(report.months_loaded)} month(s); "
        f"{report.months_unchanged} unchanged"
    )
    typer.echo(f"  games          {report.games:>8}")
    typer.echo(f"  moves          {report.moves:>8}")
    typer.echo(f"  new positions  {report.new_positions:>8}")
    typer.echo(f"  duplicates     {report.duplicates:>8}")
    typer.echo(f"  parse errors   {report.errors:>8}")
    if report.errors:
        typer.echo("See the ingest_errors table for details.", err=True)
    derived = derive_analysis(cfg)
    if derived is not None:
        typer.echo(f"  engine analysis refreshed for {derived.games} game(s)")


@app.command()
def analyze(
    ctx: typer.Context,
    games: Annotated[
        int | None, typer.Option("--games", min=1, help="Only the N most recent games.")
    ] = None,
    since: Annotated[
        str | None, typer.Option("--since", help="Only games ending on/after YYYY-MM-DD.")
    ] = None,
    deep: Annotated[
        bool,
        typer.Option("--deep", help="Re-analyse critical moments with [engine].deep_nodes."),
    ] = False,
    workers: Annotated[
        int | None, typer.Option("--workers", min=1, help="Engine processes (default: config).")
    ] = None,
) -> None:
    """Analyse games with Stockfish (resumable; newest games first)."""
    cfg: Config = ctx.obj
    try:
        since_day = date.fromisoformat(since) if since else None
    except ValueError as exc:
        typer.echo(f"--since must be YYYY-MM-DD: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    try:
        report = run_analysis(cfg, games=games, since=since_day, deep=deep, workers=workers)
    except EngineError as exc:
        typer.echo(f"Engine error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt:
        typer.echo("Interrupted; progress so far is saved. Run again to continue.", err=True)
        raise typer.Exit(code=130) from None

    rate = report.positions_analysed / report.seconds if report.seconds else 0.0
    typer.echo(f"{report.engine} ({report.settings_id})")
    typer.echo(f"  positions needed   {report.positions_needed:>9,}")
    typer.echo(f"  already cached     {report.positions_cached:>9,}")
    typer.echo(f"  analysed now       {report.positions_analysed:>9,}  ({rate:.0f}/s)")
    if report.derived:
        d = report.derived
        typer.echo(f"  games analysed     {d.games:>9,}")
        typer.echo(f"  critical moments   {d.critical_moments:>9,}")
        typer.echo(f"  tagged errors      {d.tagged_moves:>9,}")


@app.command("opponent-status")
def opponent_status(
    ctx: typer.Context,
    all_: Annotated[
        bool,
        typer.Option("--all", help="Re-check every open account, not just recent opponents."),
    ] = False,
    days: Annotated[
        int, typer.Option("--days", min=1, help="Re-check opponents from the last N days.")
    ] = fair_play.RECENT_DAYS,
    recheck_days: Annotated[
        int, typer.Option("--recheck-days", min=0, help="Skip accounts checked in the last N days.")
    ] = fair_play.RECHECK_AFTER.days,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Check at most N accounts.")
    ] = None,
) -> None:
    """Check which opponents Chess.com closed for fair-play violations (resumable)."""
    cfg: Config = ctx.obj
    since = None if all_ else date.today() - timedelta(days=days)
    last = [0.0]

    def progress(i: int, n: int) -> None:
        if time.monotonic() - last[0] >= 5 or i == n:
            last[0] = time.monotonic()
            typer.echo(f"  {i:,}/{n:,}", err=True)

    try:
        report = fair_play.refresh_statuses(
            cfg,
            ChessComClient(cfg.chesscom),
            since=since,
            recheck_after=timedelta(days=recheck_days),
            limit=limit,
            progress=progress,
        )
    except KeyboardInterrupt:
        typer.echo("Interrupted; statuses so far are saved. Run again to continue.", err=True)
        raise typer.Exit(code=130) from None

    typer.echo(f"Checked {report.checked:,} account(s); {report.failed} failed.")
    if report.remaining:
        typer.echo(f"  {report.remaining:,} more to check; run again to continue.")
    for name in report.newly_banned:
        typer.echo(f"  newly closed for fair play: {name}")
    if report.failed:
        raise typer.Exit(code=1)


@app.command("lichess-styles")
def lichess_styles(
    ctx: typer.Context,
    month: Annotated[
        str | None,
        typer.Option("--month", help="Lichess monthly file, YYYY-MM (default: two months ago)."),
    ] = None,
    per_band: Annotated[
        int, typer.Option("--per-band", min=20, help="Players sampled per 100-point band.")
    ] = 200,
    max_mb: Annotated[
        int, typer.Option("--max-mb", min=4, help="Download at most this much of the file.")
    ] = 64,
    workers: Annotated[
        int | None, typer.Option("--workers", min=1, help="Engine processes (default: config).")
    ] = None,
) -> None:
    """Measure Lichess players' style per rating band, for Play opponents above 1200."""
    from chesscoach.play.lichess import LichessError, build_styles

    cfg: Config = ctx.obj
    try:
        report = build_styles(cfg, month=month, per_band=per_band, max_mb=max_mb, workers=workers)
    except (LichessError, EngineError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt:
        typer.echo("Interrupted; analysed positions are cached. Run again to continue.", err=True)
        raise typer.Exit(code=130) from None
    typer.echo(f"Lichess {report.month}: {report.games_scanned:,} games scanned")
    typer.echo(f"  players sampled    {report.sides:>9,}")
    typer.echo(f"  positions          {report.positions:>9,}")
    typer.echo(f"  analysed now       {report.positions_analysed:>9,}")
    for band, moves in sorted(report.bands.items()):
        typer.echo(f"  Lichess {band}-{band + 99}  {moves:>7,} moves")
    typer.echo(f"Saved {report.path}")


@app.command()
def profile(
    ctx: typer.Context,
    time_class: Annotated[
        list[str] | None,
        typer.Option("--time-class", "-t", help="bullet / blitz / rapid / daily (repeatable)."),
    ] = None,
    since: Annotated[str | None, typer.Option(help="Games ending on/after YYYY-MM-DD.")] = None,
    until: Annotated[str | None, typer.Option(help="Games ending on/before YYYY-MM-DD.")] = None,
    color: Annotated[str | None, typer.Option(help="white / black.")] = None,
) -> None:
    """Print the engine-based playing profile: accuracy, errors, patterns, openings."""
    cfg: Config = ctx.obj
    try:
        flt = GameFilter(
            start=date.fromisoformat(since) if since else None,
            end=date.fromisoformat(until) if until else None,
            time_classes=tuple(time_class or ()),
            color=color,
        )
    except ValueError as exc:
        typer.echo(f"Dates must be YYYY-MM-DD: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if not cfg.paths.db_path.exists():
        typer.echo("No database yet; run `chesscoach ingest` first.", err=True)
        raise typer.Exit(code=1)

    with connect(cfg.paths.db_path, read_only=True) as con:
        tables = {
            row[0] for row in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()
        }
        if "game_accuracy" not in tables:
            typer.echo("No engine analysis yet; run `chesscoach analyze` first.", err=True)
            raise typer.Exit(code=1)
        sections = [
            ("Accuracy (Lichess game accuracy; errors per game)", prof.accuracy_summary(con, flt)),
            ("Errors per 100 moves by game phase", prof.errors_by_phase(con, flt)),
            (
                "Errors per 100 moves by clock left (share of base time)",
                prof.errors_by_clock(con, flt),
            ),
            (
                "Errors per 100 moves by thinking time (no time trouble, no opening)",
                prof.errors_by_think_time(con, flt),
            ),
            ("Converting winning / saving losing positions", prof.conversion(con, flt)),
            ("Mistake patterns, ranked by win% lost per game", prof.weaknesses(con, flt)),
            ("Openings (30+ games)", prof.opening_outcomes(con, flt)),
        ]
    for title, df in sections:
        typer.echo(f"\n## {title}")
        typer.echo(
            df.to_string(index=False, float_format=lambda x: f"{x:.2f}")
            if len(df)
            else "(no games)"
        )
    typer.echo("\n## Pattern definitions")
    for tag, text in TAGS.items():
        typer.echo(f"{tag:<16} {text}")


coach_app = typer.Typer(
    help="Ask your Claude chess coach (needs ANTHROPIC_API_KEY).", no_args_is_help=True
)
app.add_typer(coach_app, name="coach")


def _coach(cfg: Config) -> Any:
    from chesscoach.coach.agent import Coach, CoachError

    if not cfg.paths.db_path.exists():
        typer.echo(
            "No database yet; run `chesscoach sync` and `chesscoach ingest` first.", err=True
        )
        raise typer.Exit(code=1)
    try:
        return Coach(cfg)
    except (CoachError, ConfigError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc


def _ask(cfg: Config, question: str, kind: str, history: list[Any] | None = None) -> Any:
    from chesscoach.coach.agent import Callbacks, CoachError

    coach = _coach(cfg)
    callbacks = Callbacks(
        on_text=lambda text: typer.echo(text, nl=False),
        on_tool=lambda name, args: typer.secho(
            f"\n  · {name}({_args(args)})", fg=typer.colors.BRIGHT_BLACK, err=True
        ),
        on_tool_error=lambda name, error: typer.secho(
            f"    {name} failed: {error}", fg=typer.colors.YELLOW, err=True
        ),
    )
    try:
        answer = coach.ask(question, kind=kind, history=history, callbacks=callbacks)
    except CoachError as exc:
        typer.echo(f"\nCoach error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    u = answer.usage
    cost = u.cost(cfg.coach.model)
    total_in = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
    typer.secho(
        f"\n\n[{answer.tool_calls} lookups · {total_in:,} in "
        f"({u.cache_read_tokens:,} cached) / {u.output_tokens:,} out tokens"
        + (f" · ~${cost:.2f}" if cost is not None else "")
        + f" · saved as session {answer.session_id}]",
        fg=typer.colors.BRIGHT_BLACK,
        err=True,
    )
    return answer


def _args(args: dict[str, Any]) -> str:
    text = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return text if len(text) <= 120 else text[:117] + "..."


@coach_app.command("mcp")
def coach_mcp(ctx: typer.Context) -> None:
    """Serve the coach's tools over MCP (stdio) for Claude Code / Claude Desktop; no API key."""
    import anyio

    from chesscoach.coach.mcp_server import serve

    cfg: Config = ctx.obj
    if not cfg.paths.db_path.exists():
        typer.echo(
            "No database yet; run `chesscoach sync` and `chesscoach ingest` first.", err=True
        )
        raise typer.Exit(code=1)
    anyio.run(serve, cfg)


@coach_app.command("ask")
def coach_ask(
    ctx: typer.Context, question: Annotated[str, typer.Argument(help="Your question.")]
) -> None:
    """Ask one question, e.g. "Why do I lose so many blitz games on time?"."""
    _ask(ctx.obj, question, "ask")


@coach_app.command("chat")
def coach_chat(ctx: typer.Context) -> None:
    """Conversation with the coach; it keeps context until you exit (empty line or 'exit')."""
    history: list[Any] | None = None
    typer.echo("Ask your coach anything. Empty line or 'exit' to finish.")
    while True:
        try:
            question = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("", "exit", "quit"):
            break
        typer.echo("")
        history = _ask(ctx.obj, question, "chat", history).messages


@coach_app.command("review")
def coach_review(
    ctx: typer.Context,
    game_id: Annotated[
        str, typer.Argument(help="Game id (see the Game explorer), or 'latest'.")
    ] = "latest",
) -> None:
    """Review one game: turning points, mistakes, better moves, exercises."""
    from chesscoach.coach.agent import PRESETS

    _ask(ctx.obj, PRESETS["review"].format(game_id=game_id), "review")


@coach_app.command("report")
def coach_report(
    ctx: typer.Context,
    period: Annotated[
        str, typer.Argument(help="week, last-week, month, last-month or YYYY-MM.")
    ] = "week",
) -> None:
    """Have the coach go through a period report and set priorities for next week."""
    from chesscoach.coach.agent import PRESETS

    _ask(ctx.obj, PRESETS["report"].format(period=period), "report")


@coach_app.command("weaknesses")
def coach_weaknesses(ctx: typer.Context) -> None:
    """Your weaknesses across all games, ranked by frequency and impact."""
    from chesscoach.coach.agent import PRESETS

    _ask(ctx.obj, PRESETS["weaknesses"], "weaknesses")


@coach_app.command("plan")
def coach_plan(
    ctx: typer.Context,
    weeks: Annotated[int, typer.Option(min=1, max=26, help="Plan length.")] = 4,
    goal: Annotated[
        int | None, typer.Option(help="Target rating, e.g. 1400.", min=100, max=3500)
    ] = None,
) -> None:
    """A personalised training plan; key recommendations are saved to coaching memory."""
    from chesscoach.coach.agent import PRESETS

    goal_text = f", aiming for a rating of {goal}" if goal else ""
    _ask(ctx.obj, PRESETS["plan"].format(weeks=weeks, goal=goal_text), "plan")


@coach_app.command("history")
def coach_history(
    ctx: typer.Context, limit: Annotated[int, typer.Option(min=1, max=100)] = 10
) -> None:
    """Past coaching sessions (stored locally in data/coach.duckdb)."""
    from chesscoach.coach.memory import CoachMemory

    memory = CoachMemory(ctx.obj.paths.coach_db_path)
    sessions = memory.recent_sessions(limit)
    if not sessions:
        typer.echo("No coaching sessions yet.")
    for s in sessions:
        question = str(s["question"]).splitlines()[0][:90]
        typer.echo(f"{s['started_at']:%Y-%m-%d %H:%M}  {s['kind']:<10} {question}")


@coach_app.command("recs")
def coach_recs(
    ctx: typer.Context,
    done: Annotated[str | None, typer.Option(help="Mark this recommendation id done.")] = None,
    drop: Annotated[str | None, typer.Option(help="Mark this recommendation id dropped.")] = None,
    all_: Annotated[bool, typer.Option("--all", help="Include done and dropped.")] = False,
) -> None:
    """Training recommendations the coach saved, and their status."""
    from chesscoach.coach.memory import CoachMemory

    memory = CoachMemory(ctx.obj.paths.coach_db_path)
    for rec_id, status in ((done, "done"), (drop, "dropped")):
        if rec_id and not memory.set_status(rec_id, status):
            typer.echo(f"No recommendation {rec_id}", err=True)
            raise typer.Exit(code=1)
    recs = memory.recommendations(None if all_ else "open")
    if not recs:
        typer.echo("No recommendations yet." if all_ else "No open recommendations.")
    for r in recs:
        typer.echo(f"[{r['rec_id']}] {r['status']:<7} {r['focus_area']:<15} {r['title']}")
        typer.echo(f"    {r['details']}")
        typer.secho(f"    evidence: {r['evidence']}", fg=typer.colors.BRIGHT_BLACK)


kb_app = typer.Typer(help="Chess knowledge base for the coach (licensed sources).")
app.add_typer(kb_app, name="kb", no_args_is_help=True)


@kb_app.command("fetch")
def kb_fetch(
    ctx: typer.Context,
    force: Annotated[bool, typer.Option("--force", help="Download again.")] = False,
) -> None:
    """Download the enabled sources (see knowledge/sources.toml) into data/knowledge/raw."""
    from chesscoach.knowledge.fetch import FetchError, fetch_sources

    try:
        report = fetch_sources(ctx.obj, force=force)
    except FetchError as exc:
        typer.echo(f"Download failed: {exc} (already-downloaded files are kept)", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Downloaded {len(report.downloaded)} file(s), {report.bytes / 1024:,.0f} KB; "
        f"{report.skipped} already present"
    )
    for missing in report.missing:
        typer.echo(f"  not found: {missing}", err=True)


@kb_app.command("build")
def kb_build(ctx: typer.Context) -> None:
    """(Re)build the search index data/knowledge/kb.sqlite from the downloaded files."""
    from chesscoach.knowledge.index import KnowledgeError, build_index

    try:
        report = build_index(ctx.obj)
    except KnowledgeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    for source, n in report.passages.items():
        typer.echo(f"  {source:<28} {n:>6,} passages")
    typer.echo(f"  {'opening lines':<28} {report.openings:>6,}")


def _kb(cfg: Config) -> Any:
    from chesscoach.knowledge.index import KnowledgeBase, KnowledgeError, kb_path

    try:
        return KnowledgeBase(kb_path(cfg))
    except KnowledgeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


@kb_app.command("search")
def kb_search(
    ctx: typer.Context,
    query: Annotated[str, typer.Argument(help="Keywords, e.g. 'opposition king pawn'.")],
    limit: Annotated[int, typer.Option(min=1, max=20)] = 5,
) -> None:
    """Search the knowledge base the way the coach does."""
    for hit in _kb(ctx.obj).search(query, limit=limit):
        typer.secho(f"\n[{hit['passage_id']}] {hit['doc_title']} — {hit['location']}", bold=True)
        typer.secho(f"{hit['author']}, {hit['year']} · {hit['license']}", fg="bright_black")
        typer.echo(hit["text"])


@kb_app.command("verify")
def kb_verify(
    ctx: typer.Context, quote: Annotated[str, typer.Argument(help="Text to look for.")]
) -> None:
    """Check whether a quotation appears verbatim in the knowledge base."""
    hits = _kb(ctx.obj).verify_quote(quote)
    if not hits:
        typer.echo("Not found in the knowledge base.")
        raise typer.Exit(code=1)
    for hit in hits:
        typer.echo(
            f"Found: {hit['author']}, {hit['doc_title']} ({hit['year']}) — {hit['location']}"
        )


@kb_app.command("sources")
def kb_sources(ctx: typer.Context) -> None:
    """Every configured source with its licence and whether it is in the index."""
    from chesscoach.knowledge.index import KnowledgeBase, KnowledgeError, kb_path
    from chesscoach.knowledge.sources import load_sources

    try:
        indexed = {s["source_id"]: s["passages"] for s in KnowledgeBase(kb_path(ctx.obj)).sources()}
    except KnowledgeError:
        indexed = {}
    for src in load_sources(enabled_only=False):
        state = (
            "off"
            if not src.enabled
            else f"{indexed[src.id]:,} {'opening lines' if src.kind == 'openings' else 'passages'}"
            if src.id in indexed
            else "not built"
        )
        typer.secho(f"\n{src.title} — {src.author} ({src.year})  [{state}]", bold=True)
        typer.echo(f"  licence: {src.license}")
        typer.echo(f"  {src.license_note}")
        typer.secho(f"  {src.landing}", fg="bright_black")


@app.command()
def update(
    ctx: typer.Context,
    no_sync: Annotated[bool, typer.Option("--no-sync", help="Skip downloading.")] = False,
    no_analyze: Annotated[
        bool, typer.Option("--no-analyze", help="Skip Stockfish (reports still refresh).")
    ] = False,
    workers: Annotated[
        int | None, typer.Option("--workers", min=1, help="Engine processes (default: config).")
    ] = None,
    notify_: Annotated[
        bool, typer.Option("--notify", help="Desktop notification when done (notify-send).")
    ] = False,
) -> None:
    """Everything in one go: sync, ingest, analyse new games, refresh weekly/monthly reports."""
    from chesscoach.pipeline.update import UpdateBusy, describe, notify, run_update

    cfg: Config = ctx.obj
    try:
        report = run_update(cfg, sync=not no_sync, analyze=not no_analyze, workers=workers)
    except UpdateBusy as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=3) from exc
    lines = describe(report)
    for line in lines:
        typer.echo(line)
    for path in report.reports:
        typer.echo(f"  report: {path}")
    if notify_:
        title = "ChessCoach updated" if report.ok else "ChessCoach update had problems"
        body = report.latest.headline if report.latest else "; ".join(lines[-2:])
        if report.new_games:
            body = f"{report.new_games} games synced. {body}"
        notify(title, body)
    if not report.ok:
        raise typer.Exit(code=1)


@app.command()
def report(
    ctx: typer.Context,
    period: Annotated[
        str, typer.Argument(help="'week', 'month', 'last-week', 'last-month' or YYYY-MM.")
    ] = "week",
    day: Annotated[
        str | None, typer.Option("--date", help="A day inside the period (YYYY-MM-DD).")
    ] = None,
    stdout: Annotated[bool, typer.Option("--print", help="Print instead of saving.")] = False,
) -> None:
    """Write a period report (results, changes vs the 90 days before, puzzles) to reports/."""
    from datetime import timedelta

    from chesscoach.reports.build import build_report, write_report
    from chesscoach.stats.trends import month_of, week_of

    cfg: Config = ctx.obj
    try:
        ref = date.fromisoformat(day) if day else date.today()
        if period == "week":
            chosen = week_of(ref)
        elif period == "last-week":
            chosen = week_of(week_of(ref).start - timedelta(days=1))
        elif period == "month":
            chosen = month_of(ref)
        elif period == "last-month":
            chosen = month_of(month_of(ref).start - timedelta(days=1))
        else:
            chosen = month_of(parse_month(period, "period"))
    except (ValueError, ConfigError) as exc:
        typer.echo(f"Bad period or date: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if not cfg.paths.db_path.exists():
        typer.echo("No database yet; run `chesscoach update` first.", err=True)
        raise typer.Exit(code=1)
    built = build_report(cfg, chosen)
    if stdout:
        typer.echo(built.markdown)
    else:
        typer.echo(f"{built.headline}\n  report: {write_report(cfg, built)}")


schedule_app = typer.Typer(help="Daily automatic updates (systemd user timer).")
app.add_typer(schedule_app, name="schedule", no_args_is_help=True)


@schedule_app.command("show")
def schedule_show(
    ctx: typer.Context, at: Annotated[str, typer.Option("--at", help="HH:MM")] = "07:00"
) -> None:
    """Print the systemd units that `install` would write (changes nothing)."""
    from chesscoach.pipeline.schedule import UNIT, render, unit_dir

    try:
        units = render(ctx.obj, at)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"# {unit_dir() / (UNIT + '.service')}\n{units.service}")
    typer.echo(f"# {unit_dir() / (UNIT + '.timer')}\n{units.timer}")


@schedule_app.command("install")
def schedule_install(
    ctx: typer.Context, at: Annotated[str, typer.Option("--at", help="HH:MM")] = "07:00"
) -> None:
    """Install and start the daily timer (user units; no root)."""
    from chesscoach.pipeline.schedule import install

    try:
        paths = install(ctx.obj, at)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        typer.echo(f"Could not install the timer: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for path in paths:
        typer.echo(f"wrote {path}")
    typer.echo(f"Daily update scheduled at {at} (missed runs happen at the next login).")


@schedule_app.command("remove")
def schedule_remove() -> None:
    """Stop and delete the daily timer."""
    from chesscoach.pipeline.schedule import remove

    removed = remove()
    typer.echo("\n".join(f"removed {p}" for p in removed) or "No timer installed.")


@schedule_app.command("status")
def schedule_status() -> None:
    """When the timer last ran and runs next."""
    from chesscoach.pipeline.schedule import status

    typer.echo(status())


def _display(value: Any) -> str:
    if value is None or value == "":
        return "(not set)"
    return str(value)
