"""Download the enabled sources into ``data/knowledge/raw`` and record provenance.

Files are stored exactly as received. ``manifest.json`` lists, per file, the source id,
URL, retrieval time, size and SHA-256 (and for Wikipedia the page and revision id), so
every passage the coach cites can be traced to the exact bytes it came from. Already
downloaded files are skipped unless ``force`` is set.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from chesscoach import __version__
from chesscoach.collect.client import IPv4Adapter
from chesscoach.config import Config
from chesscoach.knowledge.sources import Source, load_sources

log = logging.getLogger(__name__)

WIKI_API = "https://en.wikipedia.org/w/api.php"
TIMEOUT = (5.0, 60.0)
DELAY_S = 1.0  # between requests; Wikimedia rate-limits faster anonymous clients
ATTEMPTS = 5


class FetchError(RuntimeError):
    pass


@dataclass
class FetchReport:
    downloaded: list[str] = field(default_factory=list)
    skipped: int = 0
    missing: list[str] = field(default_factory=list)  # e.g. Wikipedia titles that do not exist
    bytes: int = 0


def raw_dir(cfg: Config) -> Path:
    return cfg.paths.data_dir / "knowledge" / "raw"


def manifest_path(cfg: Config) -> Path:
    return cfg.paths.data_dir / "knowledge" / "manifest.json"


def load_manifest(cfg: Config) -> dict[str, dict[str, Any]]:
    path = manifest_path(cfg)
    if not path.exists():
        return {}
    data: dict[str, dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return data


def fetch_sources(
    cfg: Config,
    *,
    force: bool = False,
    session: requests.Session | None = None,
    sources: list[Source] | None = None,
) -> FetchReport:
    sess = session or _session(cfg)
    manifest = load_manifest(cfg)
    report = FetchReport()
    for src in sources if sources is not None else load_sources():
        if src.format == "wikipedia":
            for title in src.articles:
                rel = f"{src.id}/{_slug(title)}.json"
                if rel in manifest and not force and (raw_dir(cfg) / rel).exists():
                    report.skipped += 1
                    continue
                page = _wikipedia_page(sess, title)
                if page is None:
                    report.missing.append(f"{src.id}: {title}")
                    continue
                body = json.dumps(page, ensure_ascii=False, indent=1).encode("utf-8")
                extra = {"title": page["title"], "pageid": page["pageid"], "revid": page["revid"]}
                _store(cfg, manifest, report, src, rel, page["url"], body, extra)
                time.sleep(DELAY_S)
        else:
            for url in src.download_urls:
                rel = f"{src.id}/{url.rsplit('/', 1)[-1]}"
                if rel in manifest and not force and (raw_dir(cfg) / rel).exists():
                    report.skipped += 1
                    continue
                _store(cfg, manifest, report, src, rel, url, _get(sess, url).content, {})
                time.sleep(DELAY_S)
        _write_manifest(cfg, manifest)
    return report


def _store(
    cfg: Config,
    manifest: dict[str, dict[str, Any]],
    report: FetchReport,
    src: Source,
    rel: str,
    url: str,
    body: bytes,
    extra: dict[str, Any],
) -> None:
    path = raw_dir(cfg) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    manifest[rel] = {
        "source": src.id,
        "url": url,
        "license": src.license,
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        **extra,
    }
    report.downloaded.append(rel)
    report.bytes += len(body)
    log.info("fetched %s (%d bytes)", rel, len(body))


def _write_manifest(cfg: Config, manifest: dict[str, dict[str, Any]]) -> None:
    path = manifest_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _wikipedia_page(sess: requests.Session, title: str) -> dict[str, Any] | None:
    resp = _get(
        sess,
        WIKI_API,
        params={
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "redirects": "1",
            "prop": "extracts|revisions|info",
            "explaintext": "1",
            "exsectionformat": "wiki",
            "rvprop": "ids",
            "inprop": "url",
            "titles": title,
        },
    )
    pages = resp.json().get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing") or not pages[0].get("extract"):
        log.warning("Wikipedia article not found: %s", title)
        return None
    page = pages[0]
    return {
        "title": page["title"],
        "pageid": page["pageid"],
        "revid": page["revisions"][0]["revid"],
        "url": page["fullurl"],
        "extract": page["extract"],
    }


def _get(sess: requests.Session, url: str, **kwargs: Any) -> requests.Response:
    last = ATTEMPTS - 1
    for attempt in range(ATTEMPTS):
        wait = 2.0 * 2**attempt
        try:
            resp = sess.get(url, timeout=TIMEOUT, **kwargs)
        except requests.RequestException as exc:
            if attempt == last:
                raise FetchError(f"{url}: {exc}") from exc
        else:
            if resp.status_code == 200:
                return resp
            if resp.status_code not in (429, 500, 502, 503, 504) or attempt == last:
                raise FetchError(f"{url}: HTTP {resp.status_code}")
            retry_after = resp.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = max(wait, float(retry_after))
        log.info("retrying %s in %.0fs", url, wait)
        time.sleep(wait)
    raise AssertionError("unreachable")


def _session(cfg: Config) -> requests.Session:
    sess = requests.Session()
    contact = f"; {cfg.chesscom.contact}" if cfg.chesscom.contact else ""
    # Wikimedia asks for a descriptive User-Agent with a way to get in touch.
    sess.headers["User-Agent"] = f"chesscoach/{__version__} (personal study tool{contact})"
    if cfg.chesscom.ipv4_only:
        sess.mount("https://", IPv4Adapter())
    return sess


def _slug(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()
