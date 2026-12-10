"""Command-line entry point: `chesscoach <command>`.

Pipeline commands (sync, ingest, analyze, ...) are added milestone by milestone.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path
from typing import Annotated, Any

import typer

from chesscoach import __version__
from chesscoach.collect.client import ChessComClient, ChessComError
from chesscoach.collect.sync import MonthStatus, sync_games
from chesscoach.config import Config, ConfigError, load_config, parse_month
from chesscoach.logging_setup import configure_logging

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


def _display(value: Any) -> str:
    if value is None or value == "":
        return "(not set)"
    return str(value)
