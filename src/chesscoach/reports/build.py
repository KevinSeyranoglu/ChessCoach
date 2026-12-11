"""Period reports (weekly / monthly / any range) as Markdown in ``reports/``.

A report answers "how did this period go, and what changed?" from the database alone,
so it runs unattended after every update and needs no API. Everything that claims a
change is tested against the 90 days before the period (``stats.trends``); the rest is
plain description. The coach can read reports (tool ``get_report``) and comment.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from chesscoach.coach.memory import CoachMemory
from chesscoach.config import Config
from chesscoach.db import connect
from chesscoach.patterns.tags import TAGS
from chesscoach.stats import explore, profile, queries, trends
from chesscoach.stats.filters import GameFilter
from chesscoach.stats.trends import MetricChange, Period

log = logging.getLogger(__name__)

PUZZLES = 5
TAG_NAMES = {
    "missed_mate": "missed mates",
    "allowed_mate": "allowed mates",
    "hung_piece": "hung pieces",
    "losing_exchange": "losing exchanges",
    "allowed_fork": "allowed forks",
    "missed_material": "missed winning material",
    "missed_tactic": "missed forcing only-moves",
    "tactical_other": "other tactical errors",
    "quiet_mistake": "quiet (positional) mistakes",
}
# Which headline measure tracks a coaching recommendation of each focus area.
FOCUS_METRIC = {
    "tactics": "Blunders per game",
    "calculation": "Blunders per game",
    "time_management": "Games in time trouble",
}


@dataclass
class Report:
    period: Period
    markdown: str
    games: int
    analysed: int
    emerging: list[str] = field(default_factory=list)
    improving: list[str] = field(default_factory=list)
    headline: str = ""


def build_report(cfg: Config, period: Period, base: GameFilter | None = None) -> Report:
    pf, bf = period.filter(base), period.baseline().filter(base)
    header = [
        f"# Chess report {period.label}",
        "",
        f"*{period.start:%a %d %b %Y} – {period.end:%a %d %b %Y} · compared with the "
        f"previous {trends.BASELINE_DAYS} days · generated "
        f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC*",
        "",
    ]
    with connect(cfg.paths.db_path, read_only=True) as con:
        summary = queries.summary(con, pf)
        games = int(summary["games"] or 0)
        if games == 0:
            text = "\n".join([*header, "No games in this period."]) + "\n"
            return Report(period, text, 0, 0, headline="no games")
        analysed = trends.analysed_games(con, pf)
        report = Report(period, "", games, analysed)
        metrics = trends.metric_changes(trends.per_game(con, pf), trends.per_game(con, bf))
        lines = [*header, *_results(con, pf, summary)]
        solutions: list[str] = []
        if analysed:
            lines += _engine(metrics, analysed, games)
            lines += _patterns(con, pf, trends.pattern_changes(con, pf, bf), report)
        lines += _openings(con, pf)
        lines += _followup(cfg, con, base)
        if analysed:
            puzzles, solutions = _puzzles(con, pf)
            lines += puzzles
        lines += _notes(analysed, games)
        lines += solutions

    accuracy = next(m.period for m in metrics if m.name == "Accuracy")
    report.headline = (
        f"{games} games, score {summary['score']:.0%} (expected {summary['expected']:.0%})"
        + (f", accuracy {accuracy:.1f}" if accuracy is not None else "")
    )
    report.markdown = "\n".join(lines).rstrip() + "\n"
    return report


def write_report(cfg: Config, report: Report) -> Path:
    path = cfg.paths.reports_dir / f"{report.period.label}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.markdown, encoding="utf-8")
    return path


# --- sections -------------------------------------------------------------------------


def _results(con: duckdb.DuckDBPyConnection, f: GameFilter, s: dict[str, Any]) -> list[str]:
    out = [
        "## Results",
        "",
        f"- **{int(s['games'])} games**: {int(s['wins'])} won, {int(s['draws'])} drawn, "
        f"{int(s['losses'])} lost",
        f"- **Score {s['score']:.1%}** against {s['expected']:.1%} expected from ratings "
        f"({(s['score'] - s['expected']) * 100:+.1f} points; 95% interval "
        f"{s['ci_low']:.0%}–{s['ci_high']:.0%})",
    ]
    for r in trends.rating_changes(con, f):
        out.append(
            f"- **{r['time_class'].title()} rating** {r['start']} → {r['end']} "
            f"({r['change']:+d}, {r['games']} rated games)"
        )
    return [*out, ""]


def _engine(metrics: list[MetricChange], analysed: int, games: int) -> list[str]:
    out = [
        "## How well you played",
        "",
        f"Engine analysis of {analysed} of {games} games, against the previous "
        f"{trends.BASELINE_DAYS} days.",
        "",
        "| Measure | This period | Before | Change |",
        "|---|---|---|---|",
    ]
    for m in metrics:
        out.append(f"| {m.name} | {_fmt(m, m.period)} | {_fmt(m, m.baseline)} | {_verdict(m)} |")
    return [*out, ""]


def _patterns(
    con: duckdb.DuckDBPyConnection,
    f: GameFilter,
    patterns: list[trends.PatternChange],
    report: Report,
) -> list[str]:
    out = ["## Mistake patterns", ""]
    emerging = [p for p in patterns if p.emerging]
    improving = [p for p in patterns if p.improving]
    report.emerging = [p.tag for p in emerging]
    report.improving = [p.tag for p in improving]
    if emerging:
        out.append("**Emerging weaknesses** (more frequent than before, unlikely to be chance):")
        out += [f"- {_pattern_line(p)}" for p in emerging]
        out.append("")
    if improving:
        out.append("**Improving** (less frequent than before):")
        out += [f"- {_pattern_line(p)}" for p in improving]
        out.append("")
    if not emerging and not improving:
        out += ["No pattern changed clearly compared with before.", ""]
    weak = profile.weaknesses(con, f).head(3)
    if len(weak):
        out.append("**Costliest this period** (win% lost per game):")
        for row in weak.to_dict("records"):
            out.append(
                f"- {TAG_NAMES.get(row['tag'], row['tag'])}: costs "
                f"{row['win_pct_per_game']:.1f} win-% points per game, "
                f"{row['per_100_games']:.0f} per 100 games "
                f"({_ratio(row['vs_opponents'])} your opponents' rate)"
            )
        out.append("")
    return out


def _openings(con: duckdb.DuckDBPyConnection, f: GameFilter) -> list[str]:
    where, params = f.sql("g")
    df = con.execute(
        f"""
        SELECT opening_family, my_color, count(*) AS games, avg(my_score) AS score
        FROM game_facts g WHERE {where} AND opening_family IS NOT NULL
        GROUP BY ALL HAVING count(*) >= 3 ORDER BY games DESC LIMIT 8
        """,
        params,
    ).df()
    if not len(df):
        return []
    out = ["## Openings", "", "| Opening | As | Games | Score |", "|---|---|---|---|"]
    for r in df.to_dict("records"):
        flag = " ⚠" if r["games"] >= 5 and r["score"] <= 0.35 else ""
        out.append(
            f"| {r['opening_family']} | {r['my_color']} | {r['games']} | {r['score']:.0%}{flag} |"
        )
    if (df["score"].le(0.35) & df["games"].ge(5)).any():
        out += ["", "⚠ = 5+ games at 35% or less: worth a look on the Openings page."]
    return [*out, ""]


def _followup(cfg: Config, con: duckdb.DuckDBPyConnection, base: GameFilter | None) -> list[str]:
    if not cfg.paths.coach_db_path.exists():
        return []
    recs = CoachMemory(cfg.paths.coach_db_path).recommendations("open")
    if not recs:
        return []
    out = [
        "## Coaching recommendations: how are they going?",
        "",
        "Games since each recommendation against the 90 days before it.",
        "",
        "| Recommendation | Measure | Before | Since | Games since | Change |",
        "|---|---|---|---|---|---|",
    ]
    for rec in recs:
        made = pd.Timestamp(rec["created_at"]).date()
        since = Period(made, date.today(), "since")
        metrics = {
            m.name: m
            for m in trends.metric_changes(
                trends.per_game(con, since.filter(base)),
                trends.per_game(con, since.baseline().filter(base)),
            )
        }
        m = metrics[FOCUS_METRIC.get(rec["focus_area"], "Accuracy")]
        n = trends.analysed_games(con, since.filter(base))
        change = _verdict(m) if n >= trends.MIN_GAMES else "too early"
        out.append(
            f"| {rec['title']} ({made:%d %b}) | {m.name} | {_fmt(m, m.baseline)} | "
            f"{_fmt(m, m.period)} | {n} | {change} |"
        )
    return [*out, ""]


def _puzzles(con: duckdb.DuckDBPyConnection, f: GameFilter) -> tuple[list[str], list[str]]:
    df = explore.training_positions(con, f, None, None, PUZZLES * 10)
    df = df.drop_duplicates("game_id").head(PUZZLES)  # variety: one per game
    if not len(df):
        return [], []
    out = [
        "## Puzzles from this period's games",
        "",
        "Positions where you went wrong and one move clearly stood out. Find it before "
        "looking at the solutions at the end.",
        "",
    ]
    solutions = ["## Solutions", ""]
    for i, r in enumerate(df.to_dict("records"), start=1):
        fen = f"{r['epd']} 0 {r['move_number']}"
        out.append(
            f"{i}. **{r['side_to_move'].title()} to move** ({r['time_class']}, "
            f"{r['end_time']:%d %b}, move {r['move_number']}): `{fen}`"
        )
        solutions.append(
            f"{i}. Engine line: **{r['solution']}**. You played {r['played']} "
            f"(cost {r['win_loss']:.0f} points of win%; "
            f"{TAG_NAMES.get(r['primary_tag'], r['primary_tag'])}). [Game]({r['url']})"
        )
    return [*out, ""], [*solutions, ""]


def _notes(analysed: int, games: int) -> list[str]:
    out = [
        "## Notes",
        "",
        "- *Change* is only called better or worse when the difference from the previous "
        f"{trends.BASELINE_DAYS} days is unlikely to be chance (p < {trends.ALPHA}); "
        "small samples rarely qualify.",
        "- Patterns are the board-based tags of your mistakes and blunders "
        "(definitions on the Mistakes page).",
    ]
    if analysed < games:
        out.append(f"- {games - analysed} game(s) not analysed yet; run `chesscoach analyze`.")
    return [*out, ""]


# --- formatting -------------------------------------------------------------------------


def _fmt(m: MetricChange, value: float | None) -> str:
    if value is None:
        return "–"
    if m.unit == "share":
        return f"{value:.0%}"
    return f"{value:.2f}" if value < 10 else f"{value:.1f}"


def _verdict(m: MetricChange) -> str:
    v = m.verdict
    return v if v == "no clear change" else f"**{v}** (p = {m.p_value:.3f})"


def _pattern_line(p: trends.PatternChange) -> str:
    return (
        f"{TAG_NAMES.get(p.tag, p.tag)}: {p.per_100:.0f} per 100 games vs "
        f"{p.baseline_per_100:.0f} before ({p.count} times; p = {p.p_value:.3f}) — "
        f"{TAGS.get(p.tag, '')}"
    )


def _ratio(value: Any) -> str:
    if value is None or pd.isna(value):
        return "–"
    return f"{float(value):.2f}×"
