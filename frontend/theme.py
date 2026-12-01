"""Design tokens, formatting helpers and CSS loading shared by the dashboard."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

INK = "#17202B"
SLATE = "#5B6877"
RULE = "#D3D9E0"
PAPER = "#EDF0F3"
ACCENT = "#123C5A"
FAULT = "#E08A00"        # amber: reserved for predicted faults
FAULT_DARK = "#8A5200"
OK = "#2F8F5B"
MISS = "#B3261E"
MUTED_LINE = "#B8C1CB"

# Feeder colours. The names are Streamlit's named colours, which
# .streamlit/config.toml maps to the same hex values, so chips in the
# incident list match the map and the charts.
_FEEDER_PALETTE = [
    ("blue", "#1F6E8C"),
    ("violet", "#6B4E9B"),
    ("green", "#2F8F5B"),
    ("gray", "#5B6877"),
]


def feeder_styles(feeders) -> dict[str, tuple[str, str]]:
    """Map each feeder id to (streamlit colour name, hex), stable across reruns."""
    ordered = sorted(set(feeders))
    return {f: _FEEDER_PALETTE[i % len(_FEEDER_PALETTE)] for i, f in enumerate(ordered)}


def inject_css() -> None:
    css = (Path(__file__).with_name("style.css")).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------- formatting
def fmt_pct(value: float, digits: int = 0) -> str:
    return f"{value * 100:.{digits}f}%"


def fmt_distance(km: float | None) -> str:
    if km is None or pd.isna(km):
        return "n/a"
    if km < 0.001:
        return "under 1 m"
    if km < 1:
        return f"{km * 1000:.0f} m"
    return f"{km:.2f} km"


def fmt_day(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.day} {ts:%b}"  # portable: %-d is not supported on Windows


def fmt_clock(ts) -> str:
    return f"{pd.Timestamp(ts):%H:%M}"


def fmt_span(start, end) -> str:
    """'1 Oct, 05:00 to 07:00' or '1 Oct 23:00 to 2 Oct 01:00'."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.date() == end.date():
        return f"{fmt_day(start)}, {fmt_clock(start)} to {fmt_clock(end)}"
    return f"{fmt_day(start)} {fmt_clock(start)} to {fmt_day(end)} {fmt_clock(end)}"


def fmt_duration(delta: pd.Timedelta) -> str:
    minutes = int(delta.total_seconds() // 60)
    if minutes < 60:
        return f"{minutes} min"
    hours, rest = divmod(minutes, 60)
    return f"{hours} h" if rest == 0 else f"{hours} h {rest} min"


def plural(n: int, word: str, plural_word: str | None = None) -> str:
    return f"{n} {word if n == 1 else (plural_word or word + 's')}"
