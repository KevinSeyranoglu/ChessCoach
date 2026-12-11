from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from chesscoach import __version__
from chesscoach.cli import app
from chesscoach.config import USERNAME_ENV

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(USERNAME_ENV, raising=False)


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_show_config_uses_given_file(tmp_path: Path) -> None:
    path = tmp_path / "custom.toml"
    path.write_text('[chesscom]\nusername = "test_user"\n', encoding="utf-8")
    result = runner.invoke(app, ["--config", str(path), "show-config"])
    assert result.exit_code == 0, result.output
    assert "username = test_user" in result.stdout
    assert f"db_path = {tmp_path / 'data' / 'chess.duckdb'}" in result.stdout


def test_show_config_without_file_uses_defaults() -> None:
    result = runner.invoke(app, ["show-config"])
    assert result.exit_code == 0, result.output
    assert "defaults" in result.stdout
    assert "username = (not set)" in result.stdout


def test_bad_config_exits_with_code_2(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("[engine]\nnodes = 'lots'\n", encoding="utf-8")
    result = runner.invoke(app, ["--config", str(path), "version"])
    assert result.exit_code == 2
    assert "Configuration error" in result.output


def test_profile_without_database_exits_1(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[chesscom]\nusername = "test_user"\n', encoding="utf-8")
    result = runner.invoke(app, ["--config", str(path), "profile"])
    assert result.exit_code == 1
    assert "ingest" in result.output


def test_profile_rejects_bad_dates() -> None:
    result = runner.invoke(app, ["profile", "--since", "June"])
    assert result.exit_code == 2
