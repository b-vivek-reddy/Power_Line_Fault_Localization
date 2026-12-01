"""Unsupervised power-line anomaly clustering and fault-zone localization."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import haversine_distances

REQUIRED_SENSOR_COLUMNS = {
    "Timestamp", "Feeder_ID", "Sensor_ID", "Voltage", "Current",
    "Latitude", "Longitude"
}

def load_sensor_data(source) -> pd.DataFrame:
    df = pd.read_csv(source) if not isinstance(source, pd.DataFrame) else source.copy()
    missing = REQUIRED_SENSOR_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Sensor dataset is missing columns: {sorted(missing)}")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    for c in ["Voltage", "Current", "Latitude", "Longitude"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=list(REQUIRED_SENSOR_COLUMNS)).drop_duplicates()
    df = df.sort_values(["Sensor_ID", "Timestamp"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid sensor records remain after cleaning.")
    return df

def detect_anomalies(df: pd.DataFrame, voltage_threshold=0.12,
                     current_threshold=0.25, rolling_window=12) -> pd.DataFrame:
    """Past-only rolling median baseline per sensor; flags large relative deviations."""
    out = df.copy().sort_values(["Sensor_ID", "Timestamp"])
    grouped = out.groupby("Sensor_ID", sort=False)
    out["Voltage_Baseline"] = grouped["Voltage"].transform(
        lambda x: x.shift(1).rolling(rolling_window, min_periods=max(3, rolling_window//4)).median()
    )
    out["Current_Baseline"] = grouped["Current"].transform(
        lambda x: x.shift(1).rolling(rolling_window, min_periods=max(3, rolling_window//4)).median()
    )
    out["Voltage_Deviation"] = (
        (out["Voltage"] - out["Voltage_Baseline"]).abs()
        / out["Voltage_Baseline"].abs().replace(0, np.nan)
    )
    out["Current_Deviation"] = (
        (out["Current"] - out["Current_Baseline"]).abs()
        / out["Current_Baseline"].abs().replace(0, np.nan)
    )
    out["Anomaly"] = (
        (out["Voltage_Deviation"] >= voltage_threshold) |
        (out["Current_Deviation"] >= current_threshold)
    )
    out["Anomaly_Score"] = out[["Voltage_Deviation", "Current_Deviation"]].max(axis=1)
    return out

def cluster_anomalies(anomalies: pd.DataFrame, eps_km=0.35, min_samples=2,
                      time_window="5min") -> pd.DataFrame:
    """Run spatial DBSCAN independently within each time window and feeder."""
    out = anomalies.copy()
    out["Cluster"] = -1
    out["Time_Window"] = out["Timestamp"].dt.floor(time_window)
    out["Zone_ID"] = None
    for (feeder, window), group in out.groupby(["Feeder_ID", "Time_Window"]):
        if len(group) < min_samples:
            continue
        coords_rad = np.radians(group[["Latitude", "Longitude"]].to_numpy())
        model = DBSCAN(
            eps=eps_km / 6371.0088,
            min_samples=min_samples,
            metric="haversine",
            algorithm="ball_tree"
        )
        labels = model.fit_predict(coords_rad)
        out.loc[group.index, "Cluster"] = labels
        for label in sorted(set(labels)):
            if label == -1:
                continue
            idx = group.index[labels == label]
            zone_id = f"{feeder}_{pd.Timestamp(window).strftime('%Y%m%d%H%M')}_C{label}"
            out.loc[idx, "Zone_ID"] = zone_id
    return out


def summarize_fault_zones(clustered: pd.DataFrame, merge_radius_km=0.35,
                         max_gap_minutes=60) -> pd.DataFrame:
    """Merge repeated detections across adjacent windows into incident-level zones."""
    valid = clustered[clustered["Cluster"] >= 0].copy()
    columns = [
        "Zone_ID","Timestamp","End_Timestamp","Feeder_ID","Latitude","Longitude",
        "Sensor_Count","Observation_Count","Avg_Voltage_Deviation",
        "Avg_Current_Deviation","Avg_Anomaly_Score"
    ]
    if valid.empty:
        return pd.DataFrame(columns=columns)

    # First summarize each feeder/time-window DBSCAN cluster.
    window_zones = (valid.groupby(["Zone_ID","Time_Window","Feeder_ID","Cluster"], as_index=False)
        .agg(
            Latitude=("Latitude","mean"),
            Longitude=("Longitude","mean"),
            Sensor_Count=("Sensor_ID","nunique"),
            Observation_Count=("Sensor_ID","size"),
            Avg_Voltage_Deviation=("Voltage_Deviation","mean"),
            Avg_Current_Deviation=("Current_Deviation","mean"),
            Avg_Anomaly_Score=("Anomaly_Score","mean"),
        )
        .rename(columns={"Time_Window":"Timestamp"})
        .sort_values(["Feeder_ID","Timestamp"])
        .reset_index(drop=True))

    # Merge adjacent time-window clusters when they remain geographically close.
    incidents = []
    for feeder, group in window_zones.groupby("Feeder_ID"):
        current = []
        for _, row in group.iterrows():
            attach = False
            if current:
                prev = current[-1]
                gap = (pd.Timestamp(row["Timestamp"]) - pd.Timestamp(prev["Timestamp"])).total_seconds()/60
                a = np.radians([[row["Latitude"], row["Longitude"]]])
                b = np.radians([[prev["Latitude"], prev["Longitude"]]])
                distance = float(haversine_distances(a,b)[0,0] * 6371.0088)
                attach = gap <= max_gap_minutes and distance <= merge_radius_km
            if current and not attach:
                incidents.append(current)
                current = []
            current.append(row.to_dict())
        if current:
            incidents.append(current)

    rows = []
    for n, incident in enumerate(incidents, start=1):
        frame = pd.DataFrame(incident)
        rows.append({
            "Zone_ID": f"{frame.iloc[0]['Feeder_ID']}_INC{n:03d}",
            "Timestamp": pd.Timestamp(frame["Timestamp"].min()),
            "End_Timestamp": pd.Timestamp(frame["Timestamp"].max()),
            "Feeder_ID": frame.iloc[0]["Feeder_ID"],
            "Latitude": float(frame["Latitude"].mean()),
            "Longitude": float(frame["Longitude"].mean()),
            "Sensor_Count": int(frame["Sensor_Count"].max()),
            "Observation_Count": int(frame["Observation_Count"].sum()),
            "Avg_Voltage_Deviation": float(frame["Avg_Voltage_Deviation"].mean()),
            "Avg_Current_Deviation": float(frame["Avg_Current_Deviation"].mean()),
            "Avg_Anomaly_Score": float(frame["Avg_Anomaly_Score"].mean()),
        })
    return pd.DataFrame(rows, columns=columns).sort_values("Timestamp").reset_index(drop=True)

def validate_zones(zones: pd.DataFrame, reports: pd.DataFrame,
                   match_radius_km=0.5, time_tolerance_minutes=60):
    """One-to-one greedy matching, constrained to same feeder and time tolerance."""
    required = {"Report_ID","Reported_Timestamp","Feeder_ID","Actual_Latitude","Actual_Longitude"}
    missing = required - set(reports.columns)
    if missing:
        raise ValueError(f"Maintenance report dataset is missing columns: {sorted(missing)}")
    rep = reports.copy()
    rep["Reported_Timestamp"] = pd.to_datetime(rep["Reported_Timestamp"], errors="coerce")
    rep = rep.dropna(subset=["Reported_Timestamp","Actual_Latitude","Actual_Longitude"])
    candidates = []
    for zi, z in zones.iterrows():
        for ri, r in rep.iterrows():
            if z["Feeder_ID"] != r["Feeder_ID"]:
                continue
            dt = abs((pd.Timestamp(z["Timestamp"]) - r["Reported_Timestamp"]).total_seconds()) / 60
            if dt > time_tolerance_minutes:
                continue
            a = np.radians([[z["Latitude"], z["Longitude"]]])
            b = np.radians([[r["Actual_Latitude"], r["Actual_Longitude"]]])
            distance = float(haversine_distances(a,b)[0,0] * 6371.0088)
            if distance <= match_radius_km:
                candidates.append((distance, dt, zi, ri))
    candidates.sort()
    used_zones, used_reports, matches = set(), set(), []
    for distance, dt, zi, ri in candidates:
        if zi in used_zones or ri in used_reports:
            continue
        used_zones.add(zi); used_reports.add(ri)
        z, r = zones.loc[zi], rep.loc[ri]
        matches.append({
            "Zone_ID": z["Zone_ID"], "Report_ID": r["Report_ID"],
            "Feeder_ID": z["Feeder_ID"], "Predicted_Timestamp": z["Timestamp"],
            "Reported_Timestamp": r["Reported_Timestamp"],
            "Localization_Error_km": distance, "Time_Difference_min": dt
        })
    matches_df = pd.DataFrame(matches)
    n_pred, n_actual, n_match = len(zones), len(rep), len(matches_df)
    precision = n_match / n_pred if n_pred else 0.0
    recall = n_match / n_actual if n_actual else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    metrics = {
        "predicted_zones": n_pred, "maintenance_reports": n_actual,
        "matched_pairs": n_match, "precision": precision,
        "recall": recall, "f1_score": f1,
        "mean_localization_error_km": (
            float(matches_df["Localization_Error_km"].mean()) if n_match else None
        ),
        "match_radius_km": match_radius_km,
        "time_tolerance_minutes": time_tolerance_minutes
    }
    return matches_df, metrics

def run_pipeline(sensor_source, report_source=None, voltage_threshold=0.12,
                 current_threshold=0.25, eps_km=0.35, min_samples=2,
                 time_window="5min", match_radius_km=0.5,
                 time_tolerance_minutes=60):
    data = load_sensor_data(sensor_source)
    scored = detect_anomalies(data, voltage_threshold, current_threshold)
    anomalies = scored[scored["Anomaly"]].copy()
    clustered = cluster_anomalies(anomalies, eps_km, min_samples, time_window)
    zones = summarize_fault_zones(clustered)
    result = {
        "clean_data": data, "scored_data": scored, "anomalies": anomalies,
        "clustered_anomalies": clustered, "fault_zones": zones
    }
    if report_source is not None:
        reports = pd.read_csv(report_source) if not isinstance(report_source, pd.DataFrame) else report_source.copy()
        matches, metrics = validate_zones(zones, reports, match_radius_km, time_tolerance_minutes)
        result["maintenance_reports"] = reports
        result["matches"] = matches
        result["metrics"] = metrics
    return result
