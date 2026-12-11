"""The list of knowledge-base sources (``sources.toml``, shipped with the package)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

SOURCES_FILE = Path(__file__).with_name("sources.toml")
FORMATS = ("gutenberg", "lichess_tsv", "wikipedia")


@dataclass(frozen=True)
class Source:
    id: str
    kind: str
    format: str
    title: str
    author: str
    year: int
    license: str
    license_note: str
    landing: str
    enabled: bool
    url: str = ""
    urls: tuple[str, ...] = ()
    articles: tuple[str, ...] = ()
    notation: str = ""

    @property
    def download_urls(self) -> tuple[str, ...]:
        return (self.url,) if self.url else self.urls


def load_sources(path: Path = SOURCES_FILE, *, enabled_only: bool = True) -> list[Source]:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    out = []
    seen: set[str] = set()
    for item in raw.get("source", []):
        src = Source(
            id=item["id"],
            kind=item["kind"],
            format=item["format"],
            title=item["title"],
            author=item["author"],
            year=int(item["year"]),
            license=item["license"],
            license_note=item["license_note"],
            landing=item["landing"],
            enabled=bool(item.get("enabled", True)),
            url=item.get("url", ""),
            urls=tuple(item.get("urls", ())),
            articles=tuple(item.get("articles", ())),
            notation=item.get("notation", ""),
        )
        if src.format not in FORMATS:
            raise ValueError(f"{src.id}: unknown format {src.format!r}")
        if src.id in seen:
            raise ValueError(f"duplicate source id {src.id!r}")
        if src.format == "wikipedia" and not src.articles:
            raise ValueError(f"{src.id}: wikipedia sources need articles")
        if src.format != "wikipedia" and not src.download_urls:
            raise ValueError(f"{src.id}: no url")
        seen.add(src.id)
        if src.enabled or not enabled_only:
            out.append(src)
    return out
