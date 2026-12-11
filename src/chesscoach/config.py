"""Typed configuration loaded from config.toml, .env and environment variables.

Precedence (highest first): real environment variables, .env next to the config
file, config.toml, built-in defaults. Unknown sections and keys are rejected so a
typo cannot silently fall back to a default.
"""

from __future__ import annotations

import itertools
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from chesscoach import __version__

DEFAULT_CONFIG_FILE = Path("config.toml")
USERNAME_ENV = "CHESSCOACH_USERNAME"
# Config file path for processes that cannot take --config (dashboard, schedulers).
CONFIG_ENV = "CHESSCOACH_CONFIG"

_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
# Chess.com usernames: letters, digits, underscore and hyphen. Validated because
# the username is interpolated into API URLs and file paths.
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{3,25}$")
_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


class ConfigError(ValueError):
    """Raised when the configuration is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class ChessComConfig:
    username: str = ""
    start_month: date | None = None
    end_month: date | None = None
    contact: str = ""
    request_delay_s: float = 0.5
    max_retries: int = 5
    timeout_s: float = 30.0
    ipv4_only: bool = False

    @property
    def user_agent(self) -> str:
        agent = f"chesscoach/{__version__} (personal analytics)"
        return f"{agent} contact: {self.contact}" if self.contact else agent

    def require_username(self) -> str:
        if not self.username:
            raise ConfigError(
                f"No Chess.com username set. Add [chesscom].username to config.toml "
                f"or set {USERNAME_ENV}."
            )
        return self.username


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path
    reports_dir: Path

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "chess.duckdb"

    @property
    def engine_cache_path(self) -> Path:
        return self.data_dir / "engine_cache.duckdb"

    @property
    def coach_db_path(self) -> Path:
        """Coaching memory. Separate file: `rebuild` must never erase it."""
        return self.data_dir / "coach.duckdb"


@dataclass(frozen=True)
class EngineConfig:
    path: str = "stockfish"
    nodes: int = 300_000
    deep_nodes: int = 5_000_000
    multipv: int = 3
    workers: int = 0
    hash_mb: int = 64

    @property
    def effective_workers(self) -> int:
        if self.workers > 0:
            return self.workers
        return max(1, (os.cpu_count() or 1) - 2)


@dataclass(frozen=True)
class ClassificationConfig:
    """Upper bounds of win-probability loss (percentage points) per move category."""

    excellent: float = 2.0
    good: float = 5.0
    inaccuracy: float = 10.0
    mistake: float = 20.0


_EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class CoachConfig:
    model: str = "claude-opus-5-5"
    effort: str = "high"  # output_config.effort: low | medium | high | xhigh | max
    max_tool_rounds: int = 25  # tool-use round trips per question before giving up
    fallback: bool = True  # server-side refusal fallback ("default" routing)


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    file: Path | None = None


@dataclass(frozen=True)
class Config:
    chesscom: ChessComConfig
    paths: PathsConfig
    engine: EngineConfig = field(default_factory=EngineConfig)
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    coach: CoachConfig = field(default_factory=CoachConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    source: Path | None = None


def load_config(path: Path | None = None, env: Mapping[str, str] | None = None) -> Config:
    """Load configuration.

    With ``path=None`` the file named by $CHESSCOACH_CONFIG is used, else
    ``./config.toml`` if it exists, otherwise defaults. An explicitly given path
    must exist. Pass ``env`` to bypass the real environment and .env loading
    (used by tests).
    """
    if path is not None and not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    if path is None and env is None and os.environ.get(CONFIG_ENV):
        path = Path(os.environ[CONFIG_ENV])
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path} (from {CONFIG_ENV})")
    if path is None and DEFAULT_CONFIG_FILE.is_file():
        path = DEFAULT_CONFIG_FILE

    base_dir = path.resolve().parent if path is not None else Path.cwd()
    if env is None:
        load_dotenv(base_dir / ".env", override=False)
        env = os.environ

    raw = _read_toml(path) if path is not None else {}
    unknown = set(raw) - {"chesscom", "paths", "engine", "classification", "coach", "logging"}
    if unknown:
        raise ConfigError(f"Unknown config section(s): {', '.join(sorted(unknown))}")

    return Config(
        chesscom=_parse_chesscom(raw, env),
        paths=_parse_paths(raw, base_dir),
        engine=_parse_engine(raw),
        classification=_parse_classification(raw),
        coach=_parse_coach(raw),
        logging=_parse_logging(raw, base_dir),
        source=path.resolve() if path is not None else None,
    )


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc


def _parse_chesscom(raw: dict[str, Any], env: Mapping[str, str]) -> ChessComConfig:
    sec = _section(raw, "chesscom", ChessComConfig)
    username = env.get(USERNAME_ENV) or _str(sec, "username", "", "chesscom")
    username = username.strip().lower()
    if username and not _USERNAME_RE.match(username):
        raise ConfigError(f"Invalid Chess.com username: {username!r}")

    start = _month(sec, "start_month")
    end = _month(sec, "end_month")
    if start and end and start > end:
        raise ConfigError("[chesscom] start_month must not be after end_month")

    return ChessComConfig(
        username=username,
        start_month=start,
        end_month=end,
        contact=_str(sec, "contact", "", "chesscom"),
        request_delay_s=_float(sec, "request_delay_s", 0.5, "chesscom", minimum=0.0),
        max_retries=_int(sec, "max_retries", 5, "chesscom", minimum=0),
        timeout_s=_float(sec, "timeout_s", 30.0, "chesscom", minimum=1.0),
        ipv4_only=_bool(sec, "ipv4_only", False, "chesscom"),
    )


def _parse_paths(raw: dict[str, Any], base_dir: Path) -> PathsConfig:
    sec = _section(raw, "paths", PathsConfig)
    return PathsConfig(
        data_dir=_path(_str(sec, "data_dir", "data", "paths"), base_dir),
        reports_dir=_path(_str(sec, "reports_dir", "reports", "paths"), base_dir),
    )


def _parse_engine(raw: dict[str, Any]) -> EngineConfig:
    sec = _section(raw, "engine", EngineConfig)
    nodes = _int(sec, "nodes", 300_000, "engine", minimum=1_000)
    deep_nodes = _int(sec, "deep_nodes", 5_000_000, "engine", minimum=1_000)
    if deep_nodes < nodes:
        raise ConfigError("[engine] deep_nodes must be at least nodes")
    return EngineConfig(
        path=_str(sec, "path", "stockfish", "engine") or "stockfish",
        nodes=nodes,
        deep_nodes=deep_nodes,
        multipv=_int(sec, "multipv", 3, "engine", minimum=1),
        workers=_int(sec, "workers", 0, "engine", minimum=0),
        hash_mb=_int(sec, "hash_mb", 64, "engine", minimum=1),
    )


def _parse_classification(raw: dict[str, Any]) -> ClassificationConfig:
    sec = _section(raw, "classification", ClassificationConfig)
    bounds = [
        _float(sec, name, default, "classification", minimum=0.0)
        for name, default in (
            ("excellent", 2.0),
            ("good", 5.0),
            ("inaccuracy", 10.0),
            ("mistake", 20.0),
        )
    ]
    if any(a >= b for a, b in itertools.pairwise(bounds)) or bounds[-1] > 100:
        raise ConfigError(
            "[classification] thresholds must increase strictly: "
            "excellent < good < inaccuracy < mistake <= 100"
        )
    return ClassificationConfig(*bounds)


def _parse_logging(raw: dict[str, Any], base_dir: Path) -> LoggingConfig:
    sec = _section(raw, "logging", LoggingConfig)
    level = _str(sec, "level", "INFO", "logging").upper()
    if level not in _LOG_LEVELS:
        raise ConfigError(f"[logging] level must be one of {', '.join(sorted(_LOG_LEVELS))}")
    file = _str(sec, "file", "", "logging")
    return LoggingConfig(level=level, file=_path(file, base_dir) if file else None)


def _parse_coach(raw: dict[str, Any]) -> CoachConfig:
    sec = _section(raw, "coach", CoachConfig)
    effort = _str(sec, "effort", "high", "coach")
    if effort not in _EFFORTS:
        raise ConfigError(f"[coach] effort must be one of {', '.join(_EFFORTS)}")
    return CoachConfig(
        model=_str(sec, "model", "claude-opus-5-5", "coach") or "claude-opus-5-5",
        effort=effort,
        max_tool_rounds=_int(sec, "max_tool_rounds", 25, "coach", minimum=1),
        fallback=_bool(sec, "fallback", True, "coach"),
    )


def _section(raw: dict[str, Any], name: str, schema: type[Any]) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ConfigError(f"[{name}] must be a table")
    unknown = set(value) - {f.name for f in fields(schema)}
    if unknown:
        raise ConfigError(f"Unknown key(s) in [{name}]: {', '.join(sorted(unknown))}")
    return value


def _str(sec: dict[str, Any], key: str, default: str, where: str) -> str:
    value = sec.get(key, default)
    if not isinstance(value, str):
        raise ConfigError(f"[{where}] {key} must be a string")
    return value.strip()


def _bool(sec: dict[str, Any], key: str, default: bool, where: str) -> bool:
    value = sec.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"[{where}] {key} must be true or false")
    return value


def _int(sec: dict[str, Any], key: str, default: int, where: str, *, minimum: int) -> int:
    value = sec.get(key, default)
    # bool is a subclass of int; `nodes = true` is a mistake, not 1.
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"[{where}] {key} must be an integer")
    if value < minimum:
        raise ConfigError(f"[{where}] {key} must be >= {minimum}")
    return value


def _float(sec: dict[str, Any], key: str, default: float, where: str, *, minimum: float) -> float:
    value = sec.get(key, default)
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ConfigError(f"[{where}] {key} must be a number")
    if value < minimum:
        raise ConfigError(f"[{where}] {key} must be >= {minimum}")
    return float(value)


def _month(sec: dict[str, Any], key: str) -> date | None:
    value = _str(sec, key, "", "chesscom")
    return parse_month(value, f"[chesscom] {key}") if value else None


def parse_month(value: str, label: str = "month") -> date:
    """Parse "YYYY-MM" into the first day of that month."""
    match = _MONTH_RE.match(value.strip())
    if not match or not 1 <= int(match.group(2)) <= 12:
        raise ConfigError(f"{label} must look like YYYY-MM, got {value!r}")
    return date(int(match.group(1)), int(match.group(2)), 1)


def _path(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()
