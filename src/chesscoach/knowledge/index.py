"""Build and query the knowledge index (``data/knowledge/kb.sqlite``).

Retrieval is lexical: SQLite FTS5 with BM25 ranking over passages of a few hundred
words. No embedding model or API is needed, results are deterministic, and the coach
writes good keyword queries itself. What matters most here is provenance, not recall:
every passage keeps its source, its place in the source (part / chapter / section, or
article / section) and its licence, and its text is kept verbatim apart from removing
Gutenberg formatting marks — so a quotation can be checked character for character
(``verify_quote``) and nothing can be attributed to a source that is not in it.

The Lichess opening list is stored as a separate table (ECO, name, moves) for exact
opening lookups.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import sqlite3
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chesscoach.config import Config
from chesscoach.knowledge.fetch import load_manifest, raw_dir
from chesscoach.knowledge.sources import Source, load_sources

log = logging.getLogger(__name__)

TARGET_WORDS = 220  # passage size: enough context to quote, small enough to rank
MAX_WORDS = 360
SKIP_WIKI_SECTIONS = {
    "see also", "references", "notes", "further reading", "external links", "bibliography",
    "sources", "citations", "footnotes",
    # Second-hand quotations of famous players invite misattribution; leave them out.
    "quotation", "quotations", "quotes",
}  # fmt: skip

SCHEMA = """
CREATE TABLE sources (
    source_id TEXT PRIMARY KEY, kind TEXT, title TEXT, author TEXT, year INTEGER,
    license TEXT, license_note TEXT, landing TEXT, notation TEXT
);
CREATE TABLE passages (
    passage_id INTEGER PRIMARY KEY,
    source_id  TEXT NOT NULL REFERENCES sources,
    doc_title  TEXT NOT NULL,      -- book title or Wikipedia article title
    doc_url    TEXT NOT NULL,
    revision   TEXT,               -- Wikipedia revision id
    location   TEXT NOT NULL,      -- 'Part I › Chapter I › Some simple mates'
    ord        INTEGER NOT NULL,   -- order within the document
    text       TEXT NOT NULL,      -- verbatim, Gutenberg formatting marks removed
    norm       TEXT NOT NULL       -- normalised text for quote checking
);
CREATE VIRTUAL TABLE passages_fts USING fts5(
    text, location, doc_title,
    content='passages', content_rowid='passage_id', tokenize='porter unicode61'
);
CREATE TABLE openings (
    eco TEXT NOT NULL, name TEXT NOT NULL, family TEXT NOT NULL, pgn TEXT NOT NULL,
    norm_name TEXT NOT NULL
);
CREATE INDEX openings_norm ON openings (norm_name);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


class KnowledgeError(RuntimeError):
    """The knowledge base is missing or cannot be built."""


@dataclass(frozen=True)
class Passage:
    doc_title: str
    doc_url: str
    revision: str | None
    location: str
    text: str


@dataclass
class IndexReport:
    passages: dict[str, int] = field(default_factory=dict)
    openings: int = 0


def kb_path(cfg: Config) -> Path:
    return cfg.paths.data_dir / "knowledge" / "kb.sqlite"


def citation(hit: dict[str, Any]) -> str:
    """How to cite a passage row (from ``search`` or ``verify_quote``)."""
    if hit["source_id"] == "wikipedia":
        return f'Wikipedia, "{hit["location"]}" ({hit["doc_url"]}), CC BY-SA 4.0'
    return f"{hit['author']}, {hit['source_title']} ({hit['year']}), {hit['location']}"


# --- building -------------------------------------------------------------------------


def build_index(cfg: Config, sources: list[Source] | None = None) -> IndexReport:
    manifest = load_manifest(cfg)
    if not manifest:
        raise KnowledgeError("Nothing downloaded yet; run `chesscoach kb fetch` first.")
    target = kb_path(cfg)
    tmp = target.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    report = IndexReport()
    con = sqlite3.connect(tmp)
    try:
        con.executescript(SCHEMA)
        for src in sources if sources is not None else load_sources():
            files = sorted(rel for rel, entry in manifest.items() if entry["source"] == src.id)
            if not files:
                log.warning("%s: not downloaded; skipped (run `chesscoach kb fetch`)", src.id)
                continue
            con.execute(
                "INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (src.id, src.kind, src.title, src.author, src.year, src.license,
                 src.license_note, src.landing, src.notation),
            )  # fmt: skip
            if src.format == "lichess_tsv":
                report.openings += _load_openings(con, cfg, files)
                continue
            count = 0
            for rel in files:
                for ord_, passage in enumerate(_passages(src, cfg, rel, manifest[rel])):
                    con.execute(
                        "INSERT INTO passages (source_id, doc_title, doc_url, revision,"
                        " location, ord, text, norm) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (src.id, passage.doc_title, passage.doc_url, passage.revision,
                         passage.location, ord_, passage.text, normalize(passage.text)),
                    )  # fmt: skip
                    count += 1
            report.passages[src.id] = count
        con.execute("INSERT INTO passages_fts(passages_fts) VALUES ('rebuild')")
        con.execute("INSERT INTO meta VALUES ('manifest', ?)", (json.dumps(manifest),))
        con.commit()
    finally:
        con.close()
    tmp.replace(target)
    return report


def _passages(src: Source, cfg: Config, rel: str, entry: dict[str, Any]) -> Iterator[Passage]:
    raw = (raw_dir(cfg) / rel).read_bytes().decode("utf-8-sig")
    if src.format == "gutenberg":
        for location, text in chunk_sections(gutenberg_sections(raw)):
            yield Passage(src.title, src.landing, None, location, text)
    elif src.format == "wikipedia":
        page = json.loads(raw)
        sections = wikipedia_sections(page["title"], page["extract"])
        for location, text in chunk_sections(sections):
            yield Passage(page["title"], page["url"], str(page["revid"]), location, text)


def _load_openings(con: sqlite3.Connection, cfg: Config, files: list[str]) -> int:
    count = 0
    for rel in files:
        text = (raw_dir(cfg) / rel).read_text(encoding="utf-8")
        for row in csv.DictReader(io.StringIO(text), delimiter="\t"):
            name = row["name"].strip()
            con.execute(
                "INSERT INTO openings VALUES (?, ?, ?, ?, ?)",
                (row["eco"].strip(), name, name.split(":")[0].strip(), row["pgn"].strip(),
                 normalize_name(name)),
            )  # fmt: skip
            count += 1
    return count


# --- parsing --------------------------------------------------------------------------

_PAGE_MARK = re.compile(r"\{\d+\}")
_ITALIC = re.compile(r"(?<![A-Za-z0-9])_([^_\n]+)_(?![A-Za-z0-9])")
_ILLUSTRATION = re.compile(r"\[Illustration[^\]]*\]")


def gutenberg_body(raw: str) -> str:
    start = re.search(r"^\*\*\* ?START OF TH(E|IS) PROJECT GUTENBERG.*$", raw, re.M)
    end = re.search(r"^\*\*\* ?END OF TH(E|IS) PROJECT GUTENBERG.*$", raw, re.M)
    if not start or not end:
        raise KnowledgeError("not a Project Gutenberg text (no START/END markers)")
    return raw[start.end() : end.start()]


def gutenberg_sections(raw: str) -> list[tuple[str, list[str]]]:
    """(location, paragraphs) in reading order, headings tracked as part/chapter/section."""
    part = chapter = section = ""
    last_was_chapter = False
    out: list[tuple[str, list[str]]] = []
    for block in re.split(r"\n\s*\n", gutenberg_body(raw)):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines or _is_diagram(lines):
            continue
        text = _clean(" ".join(ln.strip() for ln in lines))
        if not re.search(r"[A-Za-z0-9]", text):  # separators such as '* * * * *'
            continue
        if len(lines) == 1 and _is_heading(text):
            title = _title(text)
            if re.match(r"^part\b", text, re.I):
                part, chapter, section = title, "", ""
            elif re.match(r"^chapter\b", text, re.I):
                chapter, section = title, ""
                last_was_chapter = True
                continue
            elif last_was_chapter:
                chapter = f"{chapter}: {title}"
            elif re.match(r"^example\b", text, re.I) and section:
                section = f"{section.split(' › ')[0]} › {title}"  # examples nest in a topic
            else:
                section = title
            last_was_chapter = False
            continue
        last_was_chapter = False
        location = " › ".join(x for x in (part, chapter, section) if x) or "Front matter"
        if out and out[-1][0] == location:
            out[-1][1].append(text)
        else:
            out.append((location, [text]))
    return out


def wikipedia_sections(title: str, extract: str) -> list[tuple[str, list[str]]]:
    path: list[str] = []
    skipping = False
    out: list[tuple[str, list[str]]] = []
    for line in extract.splitlines():
        line = line.strip()
        if not line:
            continue
        heading = re.fullmatch(r"(=+)\s*(.*?)\s*=+", line)
        if heading:
            level = len(heading.group(1)) - 1  # '== H ==' is level 1
            path = [*path[: level - 1], heading.group(2)]
            skipping = any(p.lower() in SKIP_WIKI_SECTIONS for p in path)
            continue
        if skipping:
            continue
        location = " › ".join([title, *path]) if path else title
        if out and out[-1][0] == location:
            out[-1][1].append(line)
        else:
            out.append((location, [line]))
    return out


def chunk_sections(sections: list[tuple[str, list[str]]]) -> Iterator[tuple[str, str]]:
    """Group paragraphs into passages of about TARGET_WORDS, never across sections."""
    for location, paragraphs in sections:
        buf: list[str] = []
        words = 0
        for para in _split_long(paragraphs):
            n = len(para.split())
            if buf and words + n > TARGET_WORDS:
                yield location, "\n\n".join(buf)
                buf, words = [], 0
            buf.append(para)
            words += n
        if buf:
            yield location, "\n\n".join(buf)


def _split_long(paragraphs: list[str]) -> Iterator[str]:
    for para in paragraphs:
        if len(para.split()) <= MAX_WORDS:
            yield para
            continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        buf: list[str] = []
        for sentence in sentences:
            if buf and len(" ".join([*buf, sentence]).split()) > TARGET_WORDS:
                yield " ".join(buf)
                buf = []
            buf.append(sentence)
        if buf:
            yield " ".join(buf)


def _clean(text: str) -> str:
    text = _PAGE_MARK.sub("", text)
    text = _ILLUSTRATION.sub("", text)
    text = _ITALIC.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_diagram(lines: list[str]) -> bool:
    boardish = sum(1 for ln in lines if ln.strip()[:1] in ("|", "+"))
    return boardish >= max(1, len(lines) // 2)


_HEADING_WORDS = re.compile(r"^(part|chapter|section|example|game|book)\b", re.I)


def _is_heading(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 3 or len(text) > 90 or text.endswith((",", ";")) or ";" in text:
        return False
    # Moves in descriptive notation ("K - K 4, K - K 3") are capitals too: a heading
    # needs a real word.
    if not re.search(r"[A-Za-z]{4,}", text):
        return False
    # Table-of-contents lines end in a page number ("Two Rooks and Pawns 127").
    if re.search(r"\s\d+$", text) and not _HEADING_WORDS.match(text):
        return False
    upper = sum(1 for c in letters if c.isupper())
    return upper / len(letters) >= 0.85


def _title(text: str) -> str:
    text = re.sub(r"^\d+\.\s*", "", text).strip(" .:-")
    words = text.split()
    roman = re.compile(r"^[IVXLC]+$")
    return " ".join(w if roman.match(w) else w.capitalize() for w in words)


# --- querying -------------------------------------------------------------------------

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-"})


def normalize(text: str) -> str:
    """For quote matching: unify quotes/dashes/whitespace, drop case and outer punctuation."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).replace("--", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", normalize(name)).strip()


class KnowledgeBase:
    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise KnowledgeError(
                "The knowledge base is not built; run `chesscoach kb fetch` and "
                "`chesscoach kb build`."
            )
        self.path = path

    def _con(self) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    def search(
        self, query: str, *, source_id: str | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        terms = re.findall(r"[A-Za-z0-9']+", query)
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        with self._con() as con:
            rows = con.execute(
                f"""
                SELECT p.passage_id, p.source_id, s.title AS source_title, s.author, s.year,
                       s.license, s.notation, p.doc_title, p.doc_url, p.revision,
                       p.location, p.text, bm25(passages_fts) AS score
                FROM passages_fts
                JOIN passages p ON p.passage_id = passages_fts.rowid
                JOIN sources s USING (source_id)
                WHERE passages_fts MATCH ? {"AND p.source_id = ?" if source_id else ""}
                ORDER BY score LIMIT ?
                """,
                (match, *([source_id] if source_id else []), limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def passage(self, passage_id: int) -> dict[str, Any] | None:
        with self._con() as con:
            row = con.execute(
                """
                SELECT p.*, s.title AS source_title, s.author, s.year, s.license
                FROM passages p JOIN sources s USING (source_id) WHERE passage_id = ?
                """,
                (passage_id,),
            ).fetchone()
        if row is None:
            return None
        out = dict(row)
        out.pop("norm", None)
        return out

    def verify_quote(self, quote: str) -> list[dict[str, Any]]:
        """Passages containing ``quote`` verbatim (modulo case, quotes, dashes, spacing).

        An ellipsis ('...' or '…') may elide words: every part must then appear, in
        order, in the same passage.
        """
        parts = [normalize(p).strip(" \"'") for p in re.split(r"\.\.\.|…", quote)]
        parts = [p for p in parts if p]
        if not parts:
            return []
        with self._con() as con:
            rows = con.execute(
                """
                SELECT p.passage_id, p.source_id, s.title AS source_title, s.author, s.year,
                       p.doc_title, p.doc_url, p.location, p.norm
                FROM passages p JOIN sources s USING (source_id)
                WHERE instr(p.norm, ?) > 0
                """,
                (max(parts, key=len),),
            ).fetchall()
        hits = []
        for r in rows:
            pos = 0
            for part in parts:
                pos = r["norm"].find(part, pos)
                if pos < 0:
                    break
                pos += len(part)
            else:
                hit = dict(r)
                hit.pop("norm")
                hits.append(hit)
        return hits

    def openings(self, query: str, limit: int = 15) -> list[dict[str, Any]]:
        """Opening lines whose name contains the query words, or whose ECO code matches."""
        q = query.strip()
        with self._con() as con:
            if re.fullmatch(r"[A-Ea-e]\d\d", q):
                rows = con.execute(
                    "SELECT eco, name, pgn FROM openings WHERE eco = ? ORDER BY length(pgn)"
                    " LIMIT ?",
                    (q.upper(), limit),
                ).fetchall()
            else:
                words = normalize_name(q).split()
                if not words:
                    return []
                where = " AND ".join("norm_name LIKE ?" for _ in words)
                rows = con.execute(
                    f"SELECT eco, name, pgn FROM openings WHERE {where}"
                    " ORDER BY length(name), length(pgn) LIMIT ?",
                    (*[f"%{w}%" for w in words], limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def sources(self) -> list[dict[str, Any]]:
        with self._con() as con:
            rows = con.execute(
                """
                SELECT s.*,
                       CASE WHEN s.kind = 'openings' THEN (SELECT count(*) FROM openings)
                            ELSE count(p.passage_id) END AS passages
                FROM sources s LEFT JOIN passages p USING (source_id)
                GROUP BY s.source_id ORDER BY s.kind, s.year
                """
            ).fetchall()
        return [dict(r) for r in rows]


def find_quotes(text: str, min_words: int = 6) -> list[str]:
    """Quotations in an answer worth checking: "..."/“...” spans and > blockquotes."""
    spans = re.findall(r"[\"“]([^\"“”]{10,}?)[\"”]", text)
    spans += [ln.lstrip("> ").strip() for ln in text.splitlines() if ln.startswith(">")]
    return [s.strip() for s in spans if len(s.split()) >= min_words]
