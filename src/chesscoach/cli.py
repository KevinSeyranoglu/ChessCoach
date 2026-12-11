"""Command-line entry point: `chesscoach <command>`.

Pipeline commands (sync, ingest, analyze, ...) are added milestone by milestone.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Annotated, Any

import typer

from chesscoach import __version__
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
    for section in ("chesscom", "paths", "engine", "classification", "logging"):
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
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.port",
        str(port),
        "--server.headless",
        str(no_browser).lower(),
        "--browser.gatherUsageStats",
        "false",
    ]
    raise typer.Exit(code=subprocess.call(cmd, env=env))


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


def _display(value: Any) -> str:
    if value is None or value == "":
        return "(not set)"
    return str(value)
