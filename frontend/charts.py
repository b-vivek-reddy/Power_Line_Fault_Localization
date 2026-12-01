"""Altair charts for the dashboard."""
from __future__ import annotations

import altair as alt
import pandas as pd

from . import theme

_FONT = "Public Sans, system-ui, sans-serif"


def _style(chart: alt.Chart | alt.LayerChart) -> alt.Chart | alt.LayerChart:
    return (
        chart.configure(background="#FFFFFF")
        .configure_view(stroke=None)
        .configure_axis(
            labelFont=_FONT, titleFont=_FONT, labelColor=theme.SLATE, titleColor=theme.SLATE,
            gridColor="#E6EAEE", domainColor=theme.RULE, tickColor=theme.RULE, labelFontSize=11,
            titleFontSize=11, titleFontWeight="normal",
        )
        .configure_legend(labelFont=_FONT, titleFont=_FONT)
    )


def affected_sensors(clustered: pd.DataFrame, zone: pd.Series, window: str) -> list[str]:
    """Sensors that contributed clustered anomalies to this incident."""
    end = pd.Timestamp(zone["End_Timestamp"]) + pd.Timedelta(window)
    hits = clustered[
        (clustered["Feeder_ID"] == zone["Feeder_ID"])
        & (clustered["Cluster"] >= 0)
        & (clustered["Timestamp"] >= pd.Timestamp(zone["Timestamp"]))
        & (clustered["Timestamp"] < end)
    ]
    return sorted(hits["Sensor_ID"].unique())


def evidence_chart(
    scored: pd.DataFrame,
    zone: pd.Series,
    sensors: list[str],
    reports: pd.DataFrame | None,
    window: str,
    field: str,
    axis_title: str,
    pad_hours: int = 3,
    height: int = 230,
):
    """One measurement (Voltage or Current) around an incident.

    Sensors in the zone are amber; the other sensors on the feeder are grey,
    so a drop at the affected sensors stands out against normal behaviour.
    """
    start = pd.Timestamp(zone["Timestamp"])
    end = pd.Timestamp(zone["End_Timestamp"]) + pd.Timedelta(window)
    pad = pd.Timedelta(hours=pad_hours)
    d = scored[
        (scored["Feeder_ID"] == zone["Feeder_ID"])
        & (scored["Timestamp"] >= start - pad)
        & (scored["Timestamp"] <= end + pad)
    ][["Timestamp", "Sensor_ID", field]].copy()
    d["Timestamp"] = pd.to_datetime(d["Timestamp"])

    x = alt.X("Timestamp:T", title=None, axis=alt.Axis(format="%H:%M", labelOverlap=True))
    y = alt.Y(f"{field}:Q", title=axis_title, scale=alt.Scale(zero=False))

    layers = [
        alt.Chart(pd.DataFrame({"s": [start], "e": [end]}))
        .mark_rect(color=theme.FAULT, opacity=0.13)
        .encode(x="s:T", x2="e:T"),
        alt.Chart(d[~d["Sensor_ID"].isin(sensors)])
        .mark_line(color=theme.MUTED_LINE, strokeWidth=1, opacity=0.9)
        .encode(x=x, y=y, detail="Sensor_ID:N"),
        alt.Chart(d[d["Sensor_ID"].isin(sensors)])
        .mark_line(color=theme.FAULT, strokeWidth=2)
        .encode(
            x=x, y=y, detail="Sensor_ID:N",
            tooltip=[alt.Tooltip("Sensor_ID:N", title="Sensor"),
                     alt.Tooltip("Timestamp:T", title="Time", format="%d %b %H:%M"),
                     alt.Tooltip(f"{field}:Q", title=axis_title, format=".1f")],
        ),
    ]

    if reports is not None and len(reports):
        r = reports[reports["Feeder_ID"] == zone["Feeder_ID"]].copy()
        r["Reported_Timestamp"] = pd.to_datetime(r["Reported_Timestamp"], errors="coerce")
        r = r[(r["Reported_Timestamp"] >= start - pad) & (r["Reported_Timestamp"] <= end + pad)]
        if len(r):
            rules = alt.Chart(r).encode(x="Reported_Timestamp:T")
            layers.append(rules.mark_rule(color=theme.INK, strokeDash=[4, 3], strokeWidth=1.5))
            layers.append(
                rules.mark_text(align="left", dx=5, dy=-4, baseline="bottom", color=theme.INK,
                                font=_FONT, fontSize=11)
                .encode(y=alt.value(0), text=alt.Text("Report_ID:N"))
            )

    return _style(alt.layer(*layers).properties(height=height))


def timeline_chart(
    clustered: pd.DataFrame,
    reports: pd.DataFrame | None,
    window: str,
    feeders: list[str],
    domain: tuple[pd.Timestamp, pd.Timestamp],
):
    """One lane per feeder: circles where anomalies occurred, diamonds for crew reports."""
    pts = clustered.copy()
    pts["Window"] = pts["Timestamp"].dt.floor(window)
    pts["Clustered"] = pts["Cluster"] >= 0
    agg = (
        pts.groupby(["Feeder_ID", "Window"], as_index=False)
        .agg(Readings=("Sensor_ID", "size"), Clustered=("Clustered", "any"))
    )
    agg["Kind"] = agg["Clustered"].map({True: "In a zone", False: "Isolated"})

    x = alt.X("Window:T", title=None, scale=alt.Scale(domain=[domain[0], domain[1]]),
              axis=alt.Axis(format="%d %b %H:%M", labelOverlap=True))
    y = alt.Y("Feeder_ID:N", title=None, sort=feeders, axis=alt.Axis(labelFontSize=12, labelColor=theme.INK))

    circles = (
        alt.Chart(agg)
        .mark_circle(opacity=0.9, stroke="#fff", strokeWidth=1)
        .encode(
            x=x, y=y,
            size=alt.Size("Readings:Q", scale=alt.Scale(range=[40, 260]), legend=None),
            color=alt.Color("Kind:N", legend=None,
                            scale=alt.Scale(domain=["In a zone", "Isolated"],
                                            range=[theme.FAULT, theme.MUTED_LINE])),
            tooltip=[alt.Tooltip("Feeder_ID:N", title="Feeder"),
                     alt.Tooltip("Window:T", title="Window", format="%d %b %H:%M"),
                     alt.Tooltip("Readings:Q", title="Anomalous readings"),
                     alt.Tooltip("Kind:N", title="Status")],
        )
    )
    layers = [circles]

    if reports is not None and len(reports):
        r = reports.copy()
        r["Reported_Timestamp"] = pd.to_datetime(r["Reported_Timestamp"], errors="coerce")
        layers.append(
            alt.Chart(r.dropna(subset=["Reported_Timestamp"]))
            .mark_point(shape="diamond", size=170, filled=False, color=theme.INK, strokeWidth=2)
            .encode(
                x="Reported_Timestamp:T", y=alt.Y("Feeder_ID:N", sort=feeders),
                tooltip=[alt.Tooltip("Report_ID:N", title="Report"),
                         alt.Tooltip("Reported_Timestamp:T", title="Reported", format="%d %b %H:%M")],
            )
        )

    return _style(alt.layer(*layers).properties(height=max(70 * len(feeders), 120)))
