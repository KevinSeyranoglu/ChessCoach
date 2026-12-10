"""A single filter object that every statistics query accepts.

Analysis always excludes aborted games (no result) and non-standard games
(Chess960, odds), so those exclusions are built in rather than optional.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any


@dataclass(frozen=True)
class GameFilter:
    start: date | None = None  # inclusive, UTC date of game end
    end: date | None = None  # inclusive
    time_classes: tuple[str, ...] = ()  # empty = all
    color: str | None = None  # 'white' | 'black'
    opp_elo_min: int | None = None  # opponent pre-game rating
    opp_elo_max: int | None = None
    opening_family: str | None = None
    rated_only: bool = False

    def sql(self, alias: str = "") -> tuple[str, dict[str, Any]]:
        """WHERE-clause body over ``game_facts`` plus its named parameters."""
        p = f"{alias}." if alias else ""
        clauses = [f"{p}is_standard", f"{p}my_outcome <> 'aborted'"]
        params: dict[str, Any] = {}
        if self.start is not None:
            clauses.append(f"{p}end_time >= $start")
            params["start"] = self.start
        if self.end is not None:
            clauses.append(f"{p}end_time < $end_excl")
            params["end_excl"] = self.end + timedelta(days=1)
        if self.time_classes:
            clauses.append(f"list_contains($time_classes, {p}time_class)")
            params["time_classes"] = list(self.time_classes)
        if self.color is not None:
            clauses.append(f"{p}my_color = $color")
            params["color"] = self.color
        if self.opp_elo_min is not None:
            clauses.append(f"{p}opp_pre_elo >= $opp_min")
            params["opp_min"] = self.opp_elo_min
        if self.opp_elo_max is not None:
            clauses.append(f"{p}opp_pre_elo <= $opp_max")
            params["opp_max"] = self.opp_elo_max
        if self.opening_family is not None:
            clauses.append(f"{p}opening_family = $opening_family")
            params["opening_family"] = self.opening_family
        if self.rated_only:
            clauses.append(f"{p}rated")
        return " AND ".join(clauses), params
