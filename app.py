"""Streamlit dashboard for power-line fault-zone localization.

Run with:  streamlit run app.py
Styling lives in frontend/ and .streamlit/config.toml.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from frontend import charts, maps, theme
from src.pipeline import REQUIRED_SENSOR_COLUMNS, run_pipeline

ROOT = Path(__file__).resolve().parent
WINDOWS = ["5min", "10min", "15min", "30min"]
DEFAULTS = dict(v_thr=12, c_thr=25, eps_km=0.35, min_samples=2, window="5min", match_km=0.5, tol_min=60)

st.set_page_config(
    page_title="Power-line fault localization",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="auto",
)
theme.inject_css()

for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def reset_params() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def select_zone(zone_id: str) -> None:
    st.session_state["selected_zone"] = zone_id


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw))


@st.cache_data(show_spinner=False)
def demo_sensor() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "sensor_data.csv")


@st.cache_data(show_spinner=False)
def demo_reports() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "maintenance_reports.csv")


@st.cache_data(show_spinner="Detecting anomalies and clustering…")
def analyse(sensor_df, reports_df, v_thr, c_thr, eps_km, min_samples, window, match_km, tol_min):
    return run_pipeline(
        sensor_df, reports_df,
        voltage_threshold=v_thr / 100, current_threshold=c_thr / 100,
        eps_km=eps_km, min_samples=min_samples, time_window=window,
        match_radius_km=match_km, time_tolerance_minutes=tol_min,
    )


# --------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Data")
    sensor_file = st.file_uploader(
        "Sensor readings (CSV)", type="csv",
        help="Leave empty to use the bundled synthetic demo data.",
    )
    report_file = st.file_uploader(
        "Maintenance reports (CSV, optional)", type="csv",
        help="Crew-reported fault locations. Used only to check the predictions, never to train them.",
    )

    st.markdown("### Anomaly detection")
    st.slider(
        "Voltage deviation", 5, 50, key="v_thr", format="%d%%",
        help="A reading is flagged when voltage differs from that sensor's recent median by at least this much.",
    )
    st.slider(
        "Current deviation", 5, 80, key="c_thr", format="%d%%",
        help="Same rule for current. A reading is flagged if either threshold is crossed.",
    )

    st.markdown("### Clustering")
    st.slider(
        "Cluster radius", 0.05, 2.0, step=0.05, key="eps_km", format="%.2f km",
        help="Flagged readings closer together than this are treated as one event. Larger values merge nearby events.",
    )
    st.slider(
        "Minimum readings", 2, 8, key="min_samples",
        help="Smallest number of flagged readings that can form a zone.",
    )
    st.selectbox(
        "Time window", WINDOWS, key="window", format_func=lambda w: w.replace("min", " min"),
        help="Readings are only grouped with others from the same feeder and the same window.",
    )

    st.markdown("### Validation")
    st.slider(
        "Match distance", 0.1, 2.0, step=0.1, key="match_km", format="%.1f km",
        help="A zone counts as found when a report on the same feeder lies within this distance.",
    )
    st.slider(
        "Match time tolerance", 10, 180, step=10, key="tol_min", format="%d min",
        help="...and was reported within this many minutes of the zone's start.",
    )
    st.button("Reset to defaults", on_click=reset_params, icon=":material/restart_alt:", width="stretch")

# ------------------------------------------------------- resolve datasets
using_demo = sensor_file is None
if using_demo:
    sensor_df = demo_sensor()
    reports_df = demo_reports() if report_file is None else read_csv_bytes(report_file.getvalue())
else:
    sensor_df = read_csv_bytes(sensor_file.getvalue())
    # Never validate uploaded sensor data against the bundled demo reports.
    reports_df = None if report_file is None else read_csv_bytes(report_file.getvalue())

source_label = "Synthetic demo data" if using_demo else f"Your data: {sensor_file.name}"

# ----------------------------------------------------------------- header
head_l, head_r = st.columns([4, 1.2], vertical_alignment="center")
with head_l:
    st.title("Power-line fault localization")
    st.caption("Groups abnormal voltage and current readings by place and time to estimate where a conductor has broken.")
with head_r:
    pill_cls = "pill pill--demo" if using_demo else "pill"
    st.markdown(f'<div class="pill-row"><span class="{pill_cls}">{source_label}</span></div>', unsafe_allow_html=True)

# --------------------------------------------------------------- pipeline
p = st.session_state
try:
    result = analyse(sensor_df, reports_df, p.v_thr, p.c_thr, p.eps_km, p.min_samples, p.window, p.match_km, p.tol_min)
except Exception as exc:  # noqa: BLE001 - surface any data problem to the user
    st.error(f"Could not run the analysis: {exc}")
    with st.expander("Required CSV columns", expanded=True):
        st.markdown(
            "**Sensor readings:** " + ", ".join(f"`{c}`" for c in sorted(REQUIRED_SENSOR_COLUMNS))
            + "\n\n**Maintenance reports:** `Report_ID`, `Reported_Timestamp`, `Feeder_ID`, "
              "`Actual_Latitude`, `Actual_Longitude`, `Fault_Type` (optional)"
        )
    st.stop()

clean, scored, anomalies = result["clean_data"], result["scored_data"], result["anomalies"]
clustered, zones = result["clustered_anomalies"], result["fault_zones"]
metrics = result.get("metrics")
matches = result.get("matches", pd.DataFrame())
reports = result.get("maintenance_reports")
window_delta = pd.Timedelta(p.window)
feeder_style = theme.feeder_styles(clean["Feeder_ID"].unique())
all_feeders = sorted(clean["Feeder_ID"].unique())

# ---------------------------------------------------------------- verdict
if zones.empty:
    sentence = ("No fault zones were found with these settings. Lower the deviation thresholds "
                "or widen the cluster radius to look for weaker events.")
    verdict_cls = "verdict verdict--clear"
else:
    last_end = pd.Timestamp(zones["End_Timestamp"].max()) + window_delta
    sentence = (f"{theme.plural(len(zones), 'fault zone')} predicted on "
                f"{theme.plural(zones['Feeder_ID'].nunique(), 'feeder')}, "
                f"{theme.fmt_span(zones['Timestamp'].min(), last_end)}.")
    if metrics:
        sentence += f" {metrics['matched_pairs']} of {len(zones)} matched a maintenance report"
        if metrics["mean_localization_error_km"] is not None:
            sentence += f", with a mean location error of {theme.fmt_distance(metrics['mean_localization_error_km'])}"
        sentence += "."
    verdict_cls = "verdict"
st.markdown(f'<p class="{verdict_cls}">{sentence}</p>', unsafe_allow_html=True)

with st.container(key="readout"):
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Sensor readings", f"{len(clean):,}")
    r2.metric("Flagged as anomalous", f"{len(anomalies):,}",
              help="Readings whose voltage or current crossed the deviation threshold.")
    r3.metric("Predicted fault zones", f"{len(zones):,}")
    r4.metric("Isolated readings", f"{int((clustered['Cluster'] == -1).sum()):,}",
              help="Flagged readings that did not group with any others (DBSCAN noise).")

st.write("")
tab_zones, tab_validation, tab_data = st.tabs(["Fault zones", "Validation", "Data"])

# ============================================================ FAULT ZONES
with tab_zones:
    if zones.empty:
        st.markdown('<p class="empty-note">Nothing to map yet. Adjust the settings in the sidebar.</p>',
                    unsafe_allow_html=True)
    else:
        if p.get("selected_zone") not in set(zones["Zone_ID"]):
            p["selected_zone"] = zones["Zone_ID"].iloc[0]
        selected = p["selected_zone"]
        match_by_zone = {m.Zone_ID: m for m in matches.itertuples()} if len(matches) else {}

        left, right = st.columns([1, 2], gap="medium")

        with left:
            st.markdown("#### Predicted zones")
            with st.container(key="incidents", height=min(540, 150 * len(zones) + 16), border=False):
                for z in zones.itertuples():
                    color = feeder_style[z.Feeder_ID][0]
                    lines = [
                        f":{color}[**{z.Feeder_ID}**] **{z.Zone_ID}**",
                        theme.fmt_span(z.Timestamp, pd.Timestamp(z.End_Timestamp) + window_delta),
                        f"{theme.plural(int(z.Sensor_Count), 'sensor')}, "
                        f"voltage deviates {theme.fmt_pct(z.Avg_Voltage_Deviation)}, "
                        f"current {theme.fmt_pct(z.Avg_Current_Deviation)}",
                    ]
                    if reports is not None:
                        hit = match_by_zone.get(z.Zone_ID)
                        lines.append(
                            f":green[:material/check_circle:] Matches report {hit.Report_ID}, "
                            f"{theme.fmt_distance(hit.Localization_Error_km)} away"
                            if hit else ":red[:material/error:] No matching report"
                        )
                    st.button(
                        "\n\n".join(lines), key=f"zone-{z.Zone_ID}",
                        type="primary" if z.Zone_ID == selected else "secondary",
                        on_click=select_zone, args=(z.Zone_ID,), width="stretch",
                    )

        with right:
            with st.container(key="map-panel"):
                fmap = maps.build_map(clean, clustered, zones, reports, p.eps_km, selected, feeder_style)
                st_folium(fmap, height=520, use_container_width=True, returned_objects=[],
                          key=f"map-{selected}")
                st.markdown(
                    '<p class="legend-note">Amber circles are predicted zones (radius = cluster radius). '
                    'Hollow diamonds are maintenance reports. Lines join each feeder\'s sensors in ID order; '
                    'they are not surveyed conductor routes.</p>',
                    unsafe_allow_html=True,
                )

        # ---- evidence for the selected zone
        zone = zones.set_index("Zone_ID", drop=False).loc[selected]
        z_end = pd.Timestamp(zone["End_Timestamp"]) + window_delta
        triggered = charts.affected_sensors(clustered, zone, p.window)
        st.write("")
        with st.container(key="evidence-panel"):
            st.markdown(f"#### Evidence for {selected}")
            st.markdown(
                f"Active for {theme.fmt_duration(z_end - pd.Timestamp(zone['Timestamp']))} "
                f"({theme.fmt_span(zone['Timestamp'], z_end)}). Estimated location "
                f"{zone['Latitude']:.5f}, {zone['Longitude']:.5f}. "
                f"Triggered by {', '.join(triggered)}."
            )
            ev_v, ev_c = st.columns(2)
            ev_v.altair_chart(charts.evidence_chart(scored, zone, triggered, reports, p.window,
                                                    "Voltage", "Voltage (V)"), width="stretch")
            ev_c.altair_chart(charts.evidence_chart(scored, zone, triggered, reports, p.window,
                                                    "Current", "Current (A)"), width="stretch")
            st.markdown(
                '<p class="legend-note">Amber lines are the sensors that triggered this zone; grey lines are '
                'the other sensors on the same feeder. The shaded band is the zone\'s active period'
                + ('; dashed lines mark maintenance reports.' if reports is not None else '.')
                + '</p>', unsafe_allow_html=True,
            )

        # ---- all feeders over time
        st.write("")
        with st.container(key="timeline-panel"):
            st.markdown("#### When anomalies occurred")
            t0, t1 = scored["Timestamp"].min(), scored["Timestamp"].max()
            st.altair_chart(charts.timeline_chart(clustered, reports, p.window, all_feeders, (t0, t1)),
                            width="stretch")
            st.markdown(
                '<p class="legend-note">One lane per feeder. Larger circles mean more flagged readings in that '
                'window. Amber circles belong to a zone; grey circles are isolated readings.</p>',
                unsafe_allow_html=True,
            )

# =========================================================== VALIDATION
with tab_validation:
    if using_demo:
        st.warning(
            "These results use synthetic sensor data and synthetic maintenance reports. They show that the "
            "workflow runs end to end. They are not real-world performance.",
            icon=":material/science:",
        )
    if reports is None or metrics is None:
        st.info(
            "Upload a maintenance-report CSV in the sidebar to compare predicted zones with where crews "
            "found faults. Required columns: Report_ID, Reported_Timestamp, Feeder_ID, "
            "Actual_Latitude, Actual_Longitude.",
            icon=":material/upload_file:",
        )
    else:
        n_pred, n_rep, n_match = metrics["predicted_zones"], metrics["maintenance_reports"], metrics["matched_pairs"]
        st.markdown(
            f'<p class="verdict verdict--clear">{n_match} of {n_pred} predicted zones matched a report, and '
            f'{n_match} of {n_rep} reports were found. A match needs the same feeder, a start within '
            f'{metrics["time_tolerance_minutes"]} min and a location within '
            f'{theme.fmt_distance(metrics["match_radius_km"])}.</p>',
            unsafe_allow_html=True,
        )
        with st.container(key="validation-readout"):
            a, b, c, d = st.columns(4)
            a.metric("Precision", f"{metrics['precision']:.2f}",
                     help="Share of predicted zones that matched a report.")
            b.metric("Recall", f"{metrics['recall']:.2f}",
                     help="Share of maintenance reports that a predicted zone found.")
            c.metric("F1 score", f"{metrics['f1_score']:.2f}",
                     help="Balance of precision and recall.")
            d.metric("Mean location error", theme.fmt_distance(metrics["mean_localization_error_km"]),
                     help="Average distance between a matched zone's centre and the reported location.")

        st.markdown("#### Matched pairs")
        if len(matches):
            shown = matches.assign(Localization_Error_m=matches["Localization_Error_km"] * 1000)
            st.dataframe(
                shown[["Zone_ID", "Report_ID", "Feeder_ID", "Predicted_Timestamp", "Reported_Timestamp",
                       "Localization_Error_m", "Time_Difference_min"]],
                hide_index=True, width="stretch",
                column_config={
                    "Zone_ID": "Zone", "Report_ID": "Report", "Feeder_ID": "Feeder",
                    "Predicted_Timestamp": st.column_config.DatetimeColumn("Zone start", format="D MMM, HH:mm"),
                    "Reported_Timestamp": st.column_config.DatetimeColumn("Reported", format="D MMM, HH:mm"),
                    "Localization_Error_m": st.column_config.NumberColumn("Location error", format="%.1f m"),
                    "Time_Difference_min": st.column_config.NumberColumn("Time offset", format="%d min"),
                },
            )
        else:
            st.markdown('<p class="empty-note">No zone matched a report. Try a larger match distance or time '
                        'tolerance in the sidebar.</p>', unsafe_allow_html=True)

        matched_zones = set(matches["Zone_ID"]) if len(matches) else set()
        matched_reports = set(matches["Report_ID"]) if len(matches) else set()
        false_pos = zones[~zones["Zone_ID"].isin(matched_zones)]
        missed = reports[~reports["Report_ID"].isin(matched_reports)]

        col_fp, col_miss = st.columns(2, gap="large")
        with col_fp:
            st.markdown("#### Zones with no report")
            if false_pos.empty:
                st.markdown('<p class="empty-note">None. Every predicted zone matched a report.</p>',
                            unsafe_allow_html=True)
            else:
                st.dataframe(false_pos[["Zone_ID", "Feeder_ID", "Timestamp", "Sensor_Count"]],
                             hide_index=True, width="stretch",
                             column_config={"Zone_ID": "Zone", "Feeder_ID": "Feeder",
                                            "Timestamp": st.column_config.DatetimeColumn("Start", format="D MMM, HH:mm"),
                                            "Sensor_Count": "Sensors"})
        with col_miss:
            st.markdown("#### Reports with no zone")
            if missed.empty:
                st.markdown('<p class="empty-note">None. Every report was found.</p>', unsafe_allow_html=True)
            else:
                cols = [c for c in ["Report_ID", "Feeder_ID", "Reported_Timestamp", "Fault_Type"] if c in missed]
                st.dataframe(missed[cols], hide_index=True, width="stretch",
                             column_config={"Report_ID": "Report", "Feeder_ID": "Feeder",
                                            "Reported_Timestamp": "Reported", "Fault_Type": "Type"})

        st.download_button("Download matches (CSV)", matches.to_csv(index=False),
                           "validation_matches.csv", "text/csv", icon=":material/download:")

# ================================================================== DATA
with tab_data:
    st.markdown("#### Predicted fault zones")
    zones_view = zones.copy()
    for col in ["Avg_Voltage_Deviation", "Avg_Current_Deviation", "Avg_Anomaly_Score"]:
        zones_view[col] = zones_view[col] * 100
    st.dataframe(
        zones_view, hide_index=True, width="stretch",
        column_config={
            "Zone_ID": "Zone", "Feeder_ID": "Feeder",
            "Timestamp": st.column_config.DatetimeColumn("Start", format="D MMM, HH:mm"),
            "End_Timestamp": st.column_config.DatetimeColumn("Last window", format="D MMM, HH:mm"),
            "Latitude": st.column_config.NumberColumn(format="%.5f"),
            "Longitude": st.column_config.NumberColumn(format="%.5f"),
            "Sensor_Count": "Sensors", "Observation_Count": "Readings",
            "Avg_Voltage_Deviation": st.column_config.NumberColumn("Voltage deviation", format="%.1f%%"),
            "Avg_Current_Deviation": st.column_config.NumberColumn("Current deviation", format="%.1f%%"),
            "Avg_Anomaly_Score": st.column_config.NumberColumn("Anomaly score", format="%.1f%%"),
        },
    )
    st.download_button("Download fault zones (CSV)", zones.to_csv(index=False),
                       "predicted_fault_zones.csv", "text/csv", icon=":material/download:")

    st.markdown("#### Flagged readings")
    st.caption(f"{len(anomalies):,} readings crossed a threshold"
               + ("; the first 500 are shown." if len(anomalies) > 500 else "."))
    flagged_view = clustered.head(500).copy()
    for col in ["Voltage_Deviation", "Current_Deviation", "Anomaly_Score"]:
        flagged_view[col] = flagged_view[col] * 100
    st.dataframe(
        flagged_view[["Timestamp", "Feeder_ID", "Sensor_ID", "Voltage", "Current",
                      "Voltage_Deviation", "Current_Deviation", "Cluster"]],
        hide_index=True, width="stretch",
        column_config={
            "Timestamp": st.column_config.DatetimeColumn(format="D MMM, HH:mm"),
            "Feeder_ID": "Feeder", "Sensor_ID": "Sensor",
            "Voltage": st.column_config.NumberColumn("Voltage (V)", format="%.1f"),
            "Current": st.column_config.NumberColumn("Current (A)", format="%.2f"),
            "Voltage_Deviation": st.column_config.NumberColumn("Voltage deviation", format="%.1f%%"),
            "Current_Deviation": st.column_config.NumberColumn("Current deviation", format="%.1f%%"),
            "Cluster": st.column_config.NumberColumn("Cluster", help="-1 means isolated (noise)."),
        },
    )
    st.download_button("Download flagged readings (CSV)", clustered.to_csv(index=False),
                       "clustered_anomalies.csv", "text/csv", icon=":material/download:")

    with st.expander("Preview of cleaned sensor readings"):
        st.dataframe(clean.head(100), hide_index=True, width="stretch")
