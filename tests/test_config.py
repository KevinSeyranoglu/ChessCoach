from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from chesscoach.config import USERNAME_ENV, ConfigError, load_config


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_when_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = load_config(env={})
    assert cfg.source is None
    assert cfg.chesscom.username == ""
    assert cfg.engine.nodes == 300_000
    assert cfg.paths.db_path == tmp_path / "data" / "chess.duckdb"


def test_full_file_is_parsed(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        """
        [chesscom]
        username = "Test_User"
        start_month = "2023-01"
        end_month = "2024-06"
        contact = "me@example.test"

        [engine]
        nodes = 100000
        deep_nodes = 2000000
        workers = 4

        [classification]
        excellent = 1.0
        good = 4.0
        inaccuracy = 8.0
        mistake = 15.0

        [logging]
        level = "debug"
        file = "logs/run.log"
        """,
    )
    cfg = load_config(path, env={})
    assert cfg.chesscom.username == "test_user"  # normalised for API URLs
    assert cfg.chesscom.start_month == date(2023, 1, 1)
    assert cfg.chesscom.end_month == date(2024, 6, 1)
    assert "me@example.test" in cfg.chesscom.user_agent
    assert cfg.engine.effective_workers == 4
    assert cfg.classification.mistake == 15.0
    assert cfg.logging.level == "DEBUG"
    assert cfg.logging.file == tmp_path / "logs" / "run.log"


def test_relative_paths_resolve_against_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sub = tmp_path / "project"
    sub.mkdir()
    path = write_config(sub, '[paths]\ndata_dir = "store"\n')
    monkeypatch.chdir(tmp_path)  # cwd differs from config dir
    cfg = load_config(path, env={})
    assert cfg.paths.data_dir == sub / "store"
    assert cfg.paths.raw_dir == sub / "store" / "raw"


def test_env_overrides_username(tmp_path: Path) -> None:
    path = write_config(tmp_path, '[chesscom]\nusername = "from_file"\n')
    cfg = load_config(path, env={USERNAME_ENV: "From_Env"})
    assert cfg.chesscom.username == "from_env"


def test_require_username_errors_when_missing(tmp_path: Path) -> None:
    cfg = load_config(write_config(tmp_path, ""), env={})
    with pytest.raises(ConfigError, match="username"):
        cfg.chesscom.require_username()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[chesscom]\nusernme = 'x'\n", "Unknown key"),
        ("[enigne]\nnodes = 1\n", "Unknown config section"),
        ("[chesscom]\nstart_month = '2024-13'\n", "YYYY-MM"),
        ("[chesscom]\nstart_month = '2024-05'\nend_month = '2024-01'\n", "start_month"),
        ("[chesscom]\nusername = 'bad name!'\n", "Invalid Chess.com username"),
        ("[engine]\nnodes = true\n", "integer"),
        ("[chesscom]\nipv4_only = 'yes'\n", "true or false"),
        ("[engine]\nnodes = 500000\ndeep_nodes = 100000\n", "deep_nodes"),
        ("[classification]\ngood = 1.0\n", "increase strictly"),
        ("[logging]\nlevel = 'LOUD'\n", "level"),
        ("[chesscom\n", "Invalid TOML"),
    ],
)
def test_invalid_config_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path, text), env={})


def test_explicit_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml", env={})


def test_example_config_is_valid() -> None:
    example = Path(__file__).resolve().parents[1] / "config.toml.example"
    cfg = load_config(example, env={})
    assert cfg.chesscom.username == ""
    assert cfg.engine.multipv == 3
