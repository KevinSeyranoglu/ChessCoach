"""HTTP client for the Chess.com Published Data API.

The API needs no authentication. It tolerates serial requests but rate-limits
parallel ones (HTTP 429), so this client is deliberately sequential, waits
``request_delay_s`` between calls, and retries transient failures with
exponential backoff, honouring ``Retry-After`` when the server sends it.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from chesscoach.config import ChessComConfig

log = logging.getLogger(__name__)

API_BASE = "https://api.chess.com/pub"
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
_MAX_BACKOFF_S = 120.0
# Connecting is tried once per resolved address (api.chess.com has 5 IPv6 + 5 IPv4),
# so a long connect timeout on a host with broken IPv6 stalls for minutes.
_CONNECT_TIMEOUT_S = 5.0
_ARCHIVE_URL_RE = re.compile(r"/games/(\d{4})/(\d{2})$")


class ChessComError(RuntimeError):
    """The API could not be reached or returned something unusable."""


class PlayerNotFoundError(ChessComError):
    """The username does not exist (HTTP 404/410)."""


@dataclass(frozen=True, order=True)
class MonthArchive:
    year: int
    month: int
    url: str

    @property
    def key(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"


@dataclass(frozen=True)
class FetchResult:
    content: bytes  # exact bytes as received, stored unmodified
    etag: str | None
    last_modified: str | None


def parse_archive_url(url: str) -> MonthArchive:
    match = _ARCHIVE_URL_RE.search(url)
    if not match:
        raise ChessComError(f"Unexpected archive URL: {url}")
    return MonthArchive(int(match.group(1)), int(match.group(2)), url)


class ChessComClient:
    def __init__(
        self,
        cfg: ChessComConfig,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = cfg
        self._session = session or requests.Session()
        if cfg.ipv4_only:
            self._session.mount("https://", IPv4Adapter())
        self._timeout = (min(_CONNECT_TIMEOUT_S, cfg.timeout_s), cfg.timeout_s)
        self._session.headers.update({"User-Agent": cfg.user_agent, "Accept": "application/json"})
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_request: float | None = None

    def list_archives(self, username: str) -> list[MonthArchive]:
        """All monthly archives for a player, oldest first."""
        url = f"{API_BASE}/player/{username}/games/archives"
        resp = self._request(url)
        if resp.status_code in (404, 410):
            raise PlayerNotFoundError(f"Chess.com player not found: {username}")
        if resp.status_code != 200:
            raise ChessComError(f"GET {url} -> HTTP {resp.status_code}")
        try:
            archives = resp.json()["archives"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ChessComError(f"Malformed archive list from {url}") from exc
        if not isinstance(archives, list):
            raise ChessComError(f"Malformed archive list from {url}")
        return sorted(parse_archive_url(str(u)) for u in archives)

    def fetch_month(self, archive: MonthArchive, etag: str | None = None) -> FetchResult | None:
        """Download one month. Returns None when ``etag`` still matches (HTTP 304)."""
        headers = {"If-None-Match": etag} if etag else {}
        resp = self._request(archive.url, headers)
        if resp.status_code == 304:
            return None
        if resp.status_code != 200:
            raise ChessComError(f"GET {archive.url} -> HTTP {resp.status_code}")
        return FetchResult(
            content=resp.content,
            etag=resp.headers.get("ETag"),
            last_modified=resp.headers.get("Last-Modified"),
        )

    def player_status(self, username: str) -> str | None:
        """Account status ("basic", "premium", "closed:fair_play_violations", ...);
        None when the account no longer exists."""
        url = f"{API_BASE}/player/{username.lower()}"
        resp = self._request(url)
        if resp.status_code in (404, 410):
            return None
        if resp.status_code != 200:
            raise ChessComError(f"GET {url} -> HTTP {resp.status_code}")
        try:
            status = resp.json()["status"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ChessComError(f"Malformed profile from {url}") from exc
        if not isinstance(status, str):
            raise ChessComError(f"Malformed profile from {url}")
        return status

    def _request(self, url: str, headers: dict[str, str] | None = None) -> requests.Response:
        attempts = self._cfg.max_retries + 1
        for attempt in range(1, attempts + 1):
            self._throttle()
            retry_after: float | None = None
            try:
                resp = self._session.get(url, headers=headers, timeout=self._timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                failure = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code not in _RETRY_STATUS:
                    return resp
                failure = f"HTTP {resp.status_code}"
                retry_after = _retry_after(resp)

            if attempt == attempts:
                raise ChessComError(f"GET {url} failed after {attempts} attempt(s): {failure}")
            delay = retry_after if retry_after is not None else _backoff(attempt)
            log.warning(
                "GET %s: %s; retry %d/%d in %.1fs",
                url,
                failure,
                attempt,
                attempts - 1,
                delay,
            )
            self._sleep(delay)
        raise AssertionError("unreachable")

    def _throttle(self) -> None:
        if self._last_request is not None:
            wait = self._cfg.request_delay_s - (self._monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._monotonic()


class IPv4Adapter(HTTPAdapter):
    """Binding to an IPv4 source address makes IPv6 candidates fail instantly."""

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        kwargs["source_address"] = ("0.0.0.0", 0)
        super().init_poolmanager(*args, **kwargs)


def _backoff(attempt: int) -> float:
    return min(_MAX_BACKOFF_S, 2.0**attempt) + random.uniform(0.0, 1.0)


def _retry_after(resp: requests.Response) -> float | None:
    """Seconds from a numeric Retry-After header; the HTTP-date form is ignored."""
    value = resp.headers.get("Retry-After", "")
    try:
        return min(_MAX_BACKOFF_S, max(0.0, float(value)))
    except ValueError:
        return None
