"""Knowledge base: parsing, fetching (mocked HTTP), indexing, search and quote checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import responses
from typer.testing import CliRunner

from chesscoach.cli import app
from chesscoach.coach.agent import unverified_quotes
from chesscoach.coach.memory import CoachMemory
from chesscoach.coach.tools import ToolBox, ToolInputError
from chesscoach.config import Config, load_config
from chesscoach.knowledge.fetch import WIKI_API, fetch_sources, load_manifest
from chesscoach.knowledge.index import (
    KnowledgeBase,
    build_index,
    chunk_sections,
    find_quotes,
    gutenberg_sections,
    kb_path,
    normalize,
    wikipedia_sections,
)
from chesscoach.knowledge.sources import SOURCES_FILE, Source, load_sources
from tests.factories import USER

BOOK = """The Project Gutenberg eBook of Test Chess

*** START OF THE PROJECT GUTENBERG EBOOK TEST CHESS ***

PREFACE

This little book teaches the elements.

PART I

CHAPTER I

FIRST PRINCIPLES

1. SOME SIMPLE MATES

The first thing a student should do is to learn the power of the pieces.
This is best done by learning how to {12} accomplish _quickly_ some simple mates.

+---+---+
| R | K |
+---+---+

K - K 4, K - K 3

A Difficult Ending: Two Rooks And Pawns 127

CHAPTER II

THE OPPOSITION

When the Kings face each other with one square between them, the side not
to move has the opposition, which decides many pawn endings.

*** END OF THE PROJECT GUTENBERG EBOOK TEST CHESS ***

License boilerplate that must not be indexed.
"""

WIKI_EXTRACT = """In chess, a fork is a tactic in which a piece attacks multiple enemy pieces.

== Terminology ==
A fork is an example of a double attack.

=== Royal fork ===
A knight fork of king and queen is called a royal fork.

=== Quotation ===
"Forks win games," a famous player supposedly said.

== See also ==
Pin (chess)

== References ==
Some citation that must be skipped.
"""

TSV = (
    "eco\tname\tpgn\n"
    "C45\tScotch Game\t1. e4 e5 2. Nf3 Nc6 3. d4 exd4 4. Nxd4\n"
    "C45\tScotch Game: Classical Variation\t1. e4 e5 2. Nf3 Nc6 3. d4 exd4 4. Nxd4 Bc5\n"
)


def _source(**kw: Any) -> Source:
    base: dict[str, Any] = {
        "license_note": "test",
        "landing": "https://example.org/",
        "enabled": True,
    }
    return Source(**{**base, **kw})


BOOK_SRC = _source(
    id="test-book", kind="book", format="gutenberg", title="Test Chess", author="A. Master",
    year=1920, license="Public domain", url="https://example.org/book.txt",
)  # fmt: skip
OPENINGS_SRC = _source(
    id="lichess-openings", kind="openings", format="lichess_tsv", title="Openings",
    author="Lichess contributors", year=2024, license="CC0 1.0",
    urls=("https://example.org/c.tsv",),
)  # fmt: skip
WIKI_SRC = _source(
    id="wikipedia", kind="encyclopedia", format="wikipedia", title="Wikipedia",
    author="Wikipedia contributors", year=2026, license="CC BY-SA 4.0",
    articles=("Fork (chess)", "Nope"),
)  # fmt: skip
SOURCES = [BOOK_SRC, OPENINGS_SRC, WIKI_SRC]


# --- parsing ---------------------------------------------------------------------------


def test_gutenberg_sections_track_headings_and_clean_text() -> None:
    sections = dict(gutenberg_sections(BOOK))
    mates = "Part I › Chapter I: First Principles › Some Simple Mates"
    assert mates in sections
    text = " ".join(sections[mates])
    assert "accomplish quickly some simple mates" in text  # {12} and _italic_ removed
    assert "| R |" not in text  # diagram dropped
    assert "K - K 4, K - K 3" in text  # moves are text, not a heading
    assert "Two Rooks And Pawns 127" in text  # a contents line is text, not a heading
    assert "Part I › Chapter II: The Opposition" in sections
    assert not any("boilerplate" in p for ps in sections.values() for p in ps)


def test_wikipedia_sections_skip_reference_sections() -> None:
    sections = dict(wikipedia_sections("Fork (chess)", WIKI_EXTRACT))
    assert list(sections) == [
        "Fork (chess)",
        "Fork (chess) › Terminology",
        "Fork (chess) › Terminology › Royal fork",
    ]


def test_chunks_respect_size_and_sections() -> None:
    para = " ".join(["word"] * 100)
    chunks = list(chunk_sections([("A", [para, para, para]), ("B", [para])]))
    assert [loc for loc, _ in chunks] == ["A", "A", "B"]
    assert all(len(text.split()) <= 220 for _, text in chunks)
    long = " ".join(["Long sentence here."] * 200)
    assert all(len(t.split()) <= 220 for _, t in chunk_sections([("C", [long])]))


def test_normalize_and_find_quotes() -> None:
    assert normalize("It’s  a “Test” — ok") == 'it\'s a "test" - ok'
    answer = (
        'Capablanca wrote: "the side not to move has the opposition, which decides many '
        'pawn endings". Short "quotes" are ignored.\n> A fork is an example of a double attack.'
    )
    assert find_quotes(answer) == [
        "the side not to move has the opposition, which decides many pawn endings",
        "A fork is an example of a double attack.",
    ]


def test_shipped_sources_file_is_valid() -> None:
    every = load_sources(SOURCES_FILE, enabled_only=False)
    enabled = load_sources(SOURCES_FILE)
    assert {s.id for s in enabled} <= {s.id for s in every}
    assert all(s.license and s.license_note and s.landing for s in every)
    # only sources free worldwide are on by default
    assert all("US only" not in s.license for s in enabled)


# --- fetch + build with mocked HTTP -----------------------------------------------------


@pytest.fixture
def kb_cfg(tmp_path: Path) -> Config:
    path = tmp_path / "config.toml"
    path.write_text(f'[chesscom]\nusername = "{USER}"\n', encoding="utf-8")
    return load_config(path, env={})


def _wiki_callback(request: Any) -> tuple[int, dict[str, str], str]:
    title = request.params["titles"]
    if title == "Nope":
        page: dict[str, Any] = {"title": "Nope", "missing": True}
    else:
        page = {
            "pageid": 47691,
            "title": title,
            "fullurl": "https://en.wikipedia.org/wiki/Fork_(chess)",
            "revisions": [{"revid": 123}],
            "extract": WIKI_EXTRACT,
        }
    return 200, {}, json.dumps({"query": {"pages": [page]}})


@pytest.fixture
def built(kb_cfg: Config, monkeypatch: pytest.MonkeyPatch) -> Config:
    monkeypatch.setattr("chesscoach.knowledge.fetch.DELAY_S", 0)
    with responses.RequestsMock() as mock:
        mock.get("https://example.org/book.txt", body=BOOK.encode())
        mock.get("https://example.org/c.tsv", body=TSV.encode())
        mock.add_callback(responses.GET, WIKI_API, callback=_wiki_callback)
        report = fetch_sources(kb_cfg, sources=SOURCES)
    assert report.missing == ["wikipedia: Nope"]
    assert sorted(report.downloaded) == [
        "lichess-openings/c.tsv",
        "test-book/book.txt",
        "wikipedia/fork_chess.json",
    ]
    build_index(kb_cfg, SOURCES)
    return kb_cfg


def test_manifest_records_provenance(built: Config) -> None:
    manifest = load_manifest(built)
    book = manifest["test-book/book.txt"]
    assert book["url"] == "https://example.org/book.txt"
    assert book["license"] == "Public domain" and len(book["sha256"]) == 64
    assert manifest["wikipedia/fork_chess.json"]["revid"] == 123


def test_fetch_skips_what_it_has(built: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("chesscoach.knowledge.fetch.DELAY_S", 0)
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        mock.add_callback(responses.GET, WIKI_API, callback=_wiki_callback)  # 'Nope' retried
        report = fetch_sources(built, sources=SOURCES)
    assert report.downloaded == [] and report.skipped == 3


def test_search_returns_sourced_passages(built: Config) -> None:
    kb = KnowledgeBase(kb_path(built))
    hits = kb.search("opposition pawn endings")
    assert hits[0]["source_id"] == "test-book"
    assert hits[0]["location"] == "Part I › Chapter II: The Opposition"
    assert hits[0]["author"] == "A. Master" and hits[0]["license"] == "Public domain"
    wiki = kb.search("royal fork knight", source_id="wikipedia")
    assert wiki and wiki[0]["revision"] == "123"
    assert kb.search("!!!") == []


def test_verify_quote(built: Config) -> None:
    kb = KnowledgeBase(kb_path(built))
    exact = "the side not to move has the opposition, which decides many pawn endings"
    assert [h["source_id"] for h in kb.verify_quote(exact)] == ["test-book"]
    assert kb.verify_quote("The Side  not to move HAS the opposition")  # case/spacing
    assert kb.verify_quote("When the Kings face each other ... decides many pawn endings")
    assert not kb.verify_quote("the side to move has the opposition")  # changed words
    assert not kb.verify_quote("decides many pawn endings ... When the Kings face")  # order
    assert not kb.verify_quote("Always castle before move ten")


def test_openings_lookup(built: Config) -> None:
    kb = KnowledgeBase(kb_path(built))
    assert [o["name"] for o in kb.openings("scotch classical")] == [
        "Scotch Game: Classical Variation"
    ]
    assert len(kb.openings("C45")) == 2
    assert kb.openings("  ") == []


def test_sources_listing(built: Config) -> None:
    rows = {r["source_id"]: r["passages"] for r in KnowledgeBase(kb_path(built)).sources()}
    assert rows["lichess-openings"] == 2 and rows["test-book"] > 0 and rows["wikipedia"] > 0


# --- coach integration ------------------------------------------------------------------


def test_coach_knowledge_tools(built: Config) -> None:
    box = ToolBox(built, CoachMemory(built.paths.coach_db_path))
    found = json.loads(box.run("search_knowledge", {"query": "opposition"}))
    assert found["passages"][0]["cite_as"].startswith("A. Master, Test Chess (1920), Part I")
    wiki = json.loads(box.run("search_knowledge", {"query": "fork", "source_id": "wikipedia"}))
    assert "CC BY-SA 4.0" in wiki["passages"][0]["cite_as"]
    lines = json.loads(box.run("get_opening_reference", {"query": "C45"}))
    assert len(lines["lines"]) == 2
    quote = {"quote": "A fork is an example of a double attack"}
    verdict = json.loads(box.run("verify_quote", quote))
    assert verdict["verified"] and "Wikipedia" in verdict["found_in"][0]["cite_as"]
    assert json.loads(box.run("verify_quote", {"quote": "made up words"}))["verified"] is False


def test_knowledge_tools_without_index(kb_cfg: Config) -> None:
    box = ToolBox(kb_cfg, CoachMemory(kb_cfg.paths.coach_db_path))
    with pytest.raises(ToolInputError, match="kb fetch"):
        box.run("search_knowledge", {"query": "fork"})


def test_unverified_quotes_are_flagged(built: Config, kb_cfg: Config) -> None:
    answer = (
        'As the book says, "the side not to move has the opposition, which decides many '
        'pawn endings", and "Capablanca always castled before move ten in every game".'
    )
    assert unverified_quotes(built, answer) == [
        "Capablanca always castled before move ten in every game"
    ]


def test_cli_kb_commands(built: Config) -> None:
    assert built.source is not None
    base = ["--config", str(built.source), "kb"]
    runner = CliRunner()
    out = runner.invoke(app, [*base, "search", "opposition"])
    assert out.exit_code == 0 and "The Opposition" in out.output
    ok = runner.invoke(app, [*base, "verify", "A fork is an example of a double attack"])
    assert ok.exit_code == 0 and "Found" in ok.output
    assert runner.invoke(app, [*base, "verify", "invented words here"]).exit_code == 1
    listing = runner.invoke(app, [*base, "sources"])
    assert listing.exit_code == 0 and "licence:" in listing.output
