"""Run ``chesscoach update`` daily with a systemd *user* timer (no root needed).

``Persistent=true`` makes a run missed while the computer was off happen at the next
boot; the service runs at low CPU and I/O priority. Nothing is installed until the
user asks for it (``chesscoach schedule install``); ``schedule show`` prints the units.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chesscoach.config import Config

UNIT = "chesscoach-update"
TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")

SERVICE = """\
[Unit]
Description=ChessCoach: sync, analyse and report new Chess.com games
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
WorkingDirectory={workdir}
ExecStart={exe} --config {config} update --notify
Nice=10
IOSchedulingClass=idle
TimeoutStartSec=6h
"""

TIMER = """\
[Unit]
Description=Run the ChessCoach update daily

[Timer]
OnCalendar=*-*-* {time}:00
Persistent=true
RandomizedDelaySec=10min

[Install]
WantedBy=timers.target
"""


@dataclass(frozen=True)
class Units:
    service: str
    timer: str


def unit_dir() -> Path:
    return Path.home() / ".config" / "systemd" / "user"


def render(cfg: Config, at: str = "07:00") -> Units:
    if not TIME_RE.match(at):
        raise ValueError("time must be HH:MM (24-hour)")
    if cfg.source is None:
        raise ValueError("a config file is needed (the timer passes it with --config)")
    exe = Path(sys.executable).with_name("chesscoach")
    if not exe.exists():
        found = shutil.which("chesscoach")
        if found is None:
            raise ValueError("cannot find the chesscoach executable")
        exe = Path(found)
    return Units(
        service=SERVICE.format(workdir=cfg.source.parent, exe=exe, config=cfg.source),
        timer=TIMER.format(time=at),
    )


def install(
    cfg: Config,
    at: str = "07:00",
    run: Callable[..., Any] = subprocess.run,
    directory: Path | None = None,
) -> list[Path]:
    units = render(cfg, at)
    target = directory or unit_dir()
    target.mkdir(parents=True, exist_ok=True)
    paths = [target / f"{UNIT}.service", target / f"{UNIT}.timer"]
    paths[0].write_text(units.service, encoding="utf-8")
    paths[1].write_text(units.timer, encoding="utf-8")
    _systemctl(run, "daemon-reload")
    _systemctl(run, "enable", "--now", f"{UNIT}.timer")
    return paths


def remove(run: Callable[..., Any] = subprocess.run, directory: Path | None = None) -> list[Path]:
    target = directory or unit_dir()
    paths = [target / f"{UNIT}.service", target / f"{UNIT}.timer"]
    if paths[1].exists():
        _systemctl(run, "disable", "--now", f"{UNIT}.timer", check=False)
    removed = [p for p in paths if p.exists()]
    for p in removed:
        p.unlink()
    _systemctl(run, "daemon-reload", check=False)
    return removed


def status(run: Callable[..., Any] = subprocess.run) -> str:
    result = run(
        ["systemctl", "--user", "list-timers", "--all", f"{UNIT}.timer", "--no-pager"],
        capture_output=True,
        text=True,
        check=False,
    )
    return str(result.stdout or result.stderr).strip()


def _systemctl(run: Callable[..., Any], *args: str, check: bool = True) -> None:
    run(["systemctl", "--user", *args], check=check)
