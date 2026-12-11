"""Chart palette and Plotly styling.

Colours follow the reference data-viz palette: categorical slots in fixed order,
selected separately for light and dark surfaces. Time classes own a fixed slot
(colour follows the entity, so filtering never repaints a series). Win/draw/loss
is a polarity, so it uses the diverging pair: blue / neutral grey / red. Move
quality (best ... blunder) is an ordered polarity: a diverging scale, blue arm for
good moves, grey midpoint, red arm for errors; each arm was validated as a one-hue
ordinal ramp per mode. "Me vs opponents" puts me in the first series colour and the
opponents, as the baseline, in neutral grey.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

_PALETTES: dict[str, dict[str, Any]] = {
    "light": {
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
        "win": "#2a78d6",
        "draw": "#898781",
        "loss": "#e34948",
        "ink": "#0b0b0b",
        "ink_secondary": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "baseline": "#c3c2b7",
        "surface": "#fcfcfb",
        "band": "rgba(42,120,214,0.16)",
        "me": "#2a78d6",
        "opponent": "#898781",
        "quality": ["#1c5cab", "#6da7ec", "#c3c2b7", "#ea8584", "#e34948", "#a3201f"],
    },
    "dark": {
        "series": ["#3987e5", "#d95926", "#199e70", "#c98500"],
        "win": "#3987e5",
        "draw": "#898781",
        "loss": "#e66767",
        "ink": "#f0efec",
        "ink_secondary": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "baseline": "#383835",
        "surface": "#1a1a19",
        "band": "rgba(57,135,229,0.22)",
        "me": "#3987e5",
        "opponent": "#898781",
        "quality": ["#86b6ef", "#256abf", "#6f6e68", "#a83837", "#e66767", "#f2a3a3"],
    },
}
TIME_CLASS_SLOT = {"rapid": 0, "blitz": 1, "bullet": 2, "daily": 3}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def palette() -> dict[str, Any]:
    try:
        theme_type = st.context.theme.type
    except AttributeError:  # older Streamlit: no theme detection
        theme_type = None
    return _PALETTES["dark" if theme_type == "dark" else "light"]


def time_class_color(time_class: str) -> str:
    series: list[str] = palette()["series"]
    return series[TIME_CLASS_SLOT.get(time_class, 0)]


def style(
    fig: go.Figure,
    *,
    height: int = 320,
    y_title: str | None = None,
    x_title: str | None = None,
    y_percent: bool = False,
    legend: bool = True,
) -> go.Figure:
    p = palette()
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 36 if legend else 12, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "color": p["ink_secondary"], "size": 13},
        showlegend=legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "title": None,
            "font": {"color": p["ink_secondary"]},
        },
        hoverlabel={"font": {"family": FONT}},
    )
    fig.update_xaxes(
        title=x_title,
        showgrid=False,
        linecolor=p["baseline"],
        tickfont={"color": p["muted"]},
        zeroline=False,
        automargin=True,
    )
    fig.update_yaxes(
        title=y_title,
        gridcolor=p["grid"],
        gridwidth=1,
        zeroline=False,
        tickfont={"color": p["muted"]},
        tickformat=".0%" if y_percent else None,
        automargin=True,
    )
    return fig


QUALITY_ORDER = ("best", "excellent", "good", "inaccuracy", "mistake", "blunder")


def quality_color(classification: str) -> str:
    colors: list[str] = palette()["quality"]
    return colors[QUALITY_ORDER.index(classification)]


def who_color(who: str) -> str:
    return str(palette()["me" if who == "me" else "opponent"])
