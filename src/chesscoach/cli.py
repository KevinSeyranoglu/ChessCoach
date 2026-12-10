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
from chesscoach.config import Config, ConfigError, load_config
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


def _display(value: Any) -> str:
    if value is None or value == "":
        return "(not set)"
    return str(value)
