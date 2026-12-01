"""Folium map for the dashboard."""
from __future__ import annotations

import folium
import pandas as pd

from . import theme


def _sensor_table(clean_data: pd.DataFrame) -> pd.DataFrame:
    return (
        clean_data.drop_duplicates("Sensor_ID")[["Sensor_ID", "Feeder_ID", "Latitude", "Longitude"]]
        .sort_values(["Feeder_ID", "Sensor_ID"])
    )


def _bounds(lat: pd.Series, lon: pd.Series, pad: float = 0.0015):
    return [[lat.min() - pad, lon.min() - pad], [lat.max() + pad, lon.max() + pad]]


def build_map(
    clean_data: pd.DataFrame,
    clustered: pd.DataFrame,
    zones: pd.DataFrame,
    reports: pd.DataFrame | None,
    eps_km: float,
    selected_zone: str | None,
    feeder_style: dict[str, tuple[str, str]],
) -> folium.Map:
    sensors = _sensor_table(clean_data)
    m = folium.Map(tiles=None, control_scale=True, zoom_control=True)
    # Light grey basemap that needs no API key, so the map doesn't compete with the overlays.
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri, HERE, Garmin, OpenStreetMap contributors",
        name="Basemap", max_native_zoom=16, max_zoom=19, control=False,
    ).add_to(m)

    # Feeders: sensors joined in ID order. Not a surveyed conductor route.
    feeders = folium.FeatureGroup(name="Feeders", show=True)
    for feeder, grp in sensors.groupby("Feeder_ID"):
        color = feeder_style.get(feeder, ("gray", theme.SLATE))[1]
        folium.PolyLine(
            grp[["Latitude", "Longitude"]].values.tolist(),
            color=color, weight=3, opacity=0.55, tooltip=f"Feeder {feeder}",
        ).add_to(feeders)
    feeders.add_to(m)

    # Sensors: small dots in the feeder colour.
    dots = folium.FeatureGroup(name="Sensors", show=True)
    for s in sensors.itertuples():
        color = feeder_style.get(s.Feeder_ID, ("gray", theme.SLATE))[1]
        folium.CircleMarker(
            [s.Latitude, s.Longitude], radius=3.5, color="#fff", weight=1,
            fill=True, fill_color=color, fill_opacity=1, tooltip=f"{s.Sensor_ID}",
        ).add_to(dots)
    dots.add_to(m)

    # Anomalous sensors: one ring per sensor, amber when part of a cluster, grey when isolated.
    if len(clustered):
        flagged = (
            clustered.assign(InCluster=clustered["Cluster"] >= 0)
            .groupby(["Sensor_ID", "Latitude", "Longitude"], as_index=False)
            .agg(Readings=("Sensor_ID", "size"), InCluster=("InCluster", "any"))
        )
        rings = folium.FeatureGroup(name="Anomalous sensors", show=True)
        for r in flagged.itertuples():
            folium.CircleMarker(
                [r.Latitude, r.Longitude], radius=8,
                color=theme.FAULT_DARK if r.InCluster else theme.SLATE, weight=2,
                fill=True, fill_color=theme.FAULT if r.InCluster else "#fff",
                fill_opacity=0.9 if r.InCluster else 0.4,
                tooltip=f"{r.Sensor_ID}: {r.Readings} anomalous readings"
                        + ("" if r.InCluster else " (isolated)"),
            ).add_to(rings)
        rings.add_to(m)

    # Predicted zones: translucent circle with the clustering radius.
    zone_layer = folium.FeatureGroup(name="Predicted zones", show=True)
    for z in zones.itertuples():
        is_sel = z.Zone_ID == selected_zone
        folium.Circle(
            [z.Latitude, z.Longitude], radius=max(eps_km * 1000, 60),
            color=theme.FAULT_DARK, weight=3 if is_sel else 1.5,
            dash_array=None if is_sel else "5 4",
            fill=True, fill_color=theme.FAULT, fill_opacity=0.22 if is_sel else 0.10,
            tooltip=(f"{z.Zone_ID}: {theme.plural(int(z.Sensor_Count), 'sensor')}, "
                     f"{theme.fmt_span(z.Timestamp, z.End_Timestamp)}"),
        ).add_to(zone_layer)
    zone_layer.add_to(m)

    # Maintenance reports: hollow diamonds.
    if reports is not None and len(reports):
        rep_layer = folium.FeatureGroup(name="Maintenance reports", show=True)
        diamond = (
            '<div style="width:13px;height:13px;background:#fff;'
            f'border:2.5px solid {theme.INK};transform:rotate(45deg);"></div>'
        )
        for r in reports.itertuples():
            kind = getattr(r, "Fault_Type", "")
            folium.Marker(
                [r.Actual_Latitude, r.Actual_Longitude],
                icon=folium.DivIcon(html=diamond, icon_size=(13, 13), icon_anchor=(6, 6)),
                tooltip=f"Report {r.Report_ID}" + (f": {kind}" if isinstance(kind, str) and kind else ""),
            ).add_to(rep_layer)
        rep_layer.add_to(m)

    # Viewport: selected zone if there is one, otherwise everything.
    sel = zones[zones["Zone_ID"] == selected_zone]
    if len(sel):
        z = sel.iloc[0]
        pad = max(eps_km / 111.0 * 2.2, 0.003)
        m.fit_bounds([[z.Latitude - pad, z.Longitude - pad], [z.Latitude + pad, z.Longitude + pad]])
    else:
        m.fit_bounds(_bounds(sensors["Latitude"], sensors["Longitude"]))

    folium.LayerControl(collapsed=True, position="topright").add_to(m)
    return m
