# DBSCAN-Based Localization of Power Line Breakage Zones

## Project type
Unsupervised Machine Learning — anomaly detection followed by density-based spatial clustering.

## Objectives
1. Collect voltage/current sensor readings across distribution feeder segments.
2. Apply DBSCAN to cluster co-occurring anomalous readings into likely breakage zones.
3. Validate clustered zones against maintenance-crew fault-location reports.

## What is included
- `data/sensor_data.csv`: reproducible synthetic feeder sensor data (3 feeders, 36 sensors, 2 days at 5-minute intervals).
- `data/maintenance_reports.csv`: synthetic ground-truth maintenance reports for demonstration.
- `src/pipeline.py`: data cleaning, rolling-baseline anomaly detection, time-windowed spatial DBSCAN, fault-zone summarization and report matching.
- `run_project.py`: runs the pipeline and writes CSV/JSON outputs.
- `app.py`: Streamlit dashboard (layout and interaction).
- `frontend/`: dashboard styling (`style.css`), map (`maps.py`), charts (`charts.py`) and shared colours/formatting (`theme.py`).
- `.streamlit/config.toml`: theme colours and toolbar settings.
- `outputs/`: populated when the CLI runner is executed.

## Important research integrity note
The included dataset and maintenance reports are synthetic. They are intended to demonstrate the complete workflow and make the project runnable. Do not describe the resulting metrics as real-world performance. For a research evaluation, replace them with operational sensor data and independently collected maintenance reports. A simulated match is not field validation.

## Dataset schema

### Sensor data
`Timestamp, Feeder_ID, Sensor_ID, Voltage, Current, Latitude, Longitude`

Each row is one sensor observation. Voltage and current are numeric; coordinates identify the sensor location.

### Maintenance reports
`Report_ID, Reported_Timestamp, Feeder_ID, Actual_Latitude, Actual_Longitude, Fault_Type`

Reports are used only after clustering for validation. They are not used to train DBSCAN.

## Setup (Windows PowerShell)

```powershell
cd Power_Line_Fault_Localization
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the machine-learning pipeline

```powershell
python run_project.py
```

Generated outputs:
- `outputs/anomalies.csv`
- `outputs/clustered_anomalies.csv`
- `outputs/predicted_fault_zones.csv`
- `outputs/validation_matches.csv`
- `outputs/metrics.json`

## Launch dashboard

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit. The dashboard uses the bundled demo files by default; upload your own CSVs to run on new data.

### Using the dashboard
- **Fault zones tab:** pick a predicted zone from the list. The map re-centres on it and the evidence charts show voltage and current at the sensors that triggered it, against the other sensors on the same feeder. The timeline shows when each feeder had anomalies.
- **Validation tab:** precision, recall, F1 and location error against maintenance reports, plus zones with no report and reports with no zone. Validation only runs when reports are available: the bundled reports are used only with the bundled sensor data, never with uploaded sensor data.
- **Data tab:** tables and CSV downloads.
- The sidebar holds uploads and all model parameters, with a reset button.

The map needs an internet connection for the basemap (Esri light grey) and the Leaflet library. Headline fonts (Barlow Condensed, Public Sans) load from Google Fonts and fall back to system fonts when offline.

## Methodology

### 1. Preprocessing
- Parse timestamps and numeric columns.
- Remove duplicates and rows missing required fields.
- Sort observations by sensor and time.

### 2. Unsupervised anomaly detection
A past-only rolling median baseline is calculated independently for each sensor. Relative deviations are:

`voltage_deviation = abs(voltage - voltage_baseline) / abs(voltage_baseline)`

`current_deviation = abs(current - current_baseline) / abs(current_baseline)`

A reading is flagged if either deviation crosses its configured threshold. The default thresholds (12% voltage and 25% current) are demonstration settings and must be calibrated to the feeder's normal operating envelope.

### 3. DBSCAN clustering
DBSCAN is run separately for each feeder and time window using latitude/longitude and the Haversine metric. `eps_km` is converted to radians using Earth's mean radius. This avoids grouping events from different times or separate feeders. Cluster label `-1` means noise.

### 4. Fault-zone estimation
The mean latitude/longitude of the sensor points in each non-noise cluster is used as an estimated zone centroid. It is a zone estimate, not necessarily the exact physical break location.

### 5. Maintenance validation
Predicted zones are matched one-to-one to maintenance reports on the same feeder, within a spatial radius and time tolerance. Precision, recall, F1 and mean localization error are calculated from these matches. The matching thresholds should be chosen before evaluating a real test set.

## Important limitations and next research improvements
1. A statistical anomaly is not automatically a broken conductor. Switching, load changes, sensor faults and other electrical events can also cause deviations.
2. The rolling median is a simple baseline. For real feeders, incorporate load/season/time-of-day context and robust historical operating ranges.
3. DBSCAN uses geographic proximity, not electrical connectivity. A stronger version should use the feeder topology/line graph and distance along the conductor.
4. Tune `eps`, `min_samples`, thresholds and time window on a development set, then report results on a separate held-out period.
5. Use one-to-one matching for validation; report the chosen spatial/time tolerances.
6. Real deployment requires utility engineering review, protection-system context and safe operational procedures. This model is a decision-support prototype, not an autonomous protection system.

## Viva explanation
**Why unsupervised learning?** Labelled fault events are often scarce, inconsistent or delayed. The method first finds unusual patterns without needing fault labels; maintenance reports are reserved for evaluation.

**Why DBSCAN?** It finds dense groups of nearby anomaly observations, does not require a predefined cluster count, can discover irregularly shaped groups and labels isolated points as noise.

**Why voltage and current together?** Their combined behaviour provides richer evidence than either signal alone. The thresholds and signatures remain feeder-specific.

**Why time windows?** Spatially close anomalies at unrelated times should not be grouped as one incident.

**What does cluster -1 mean?** An anomaly observation that does not belong to a DBSCAN density cluster under the selected parameters.

**What is the output?** Candidate fault zones with feeder, time, centroid, number of distinct sensors and average anomaly deviations.

**How is it validated?** Candidate zones are compared to independently supplied maintenance reports using same-feeder, time-window and geographic-distance constraints.

## Suggested future work
- Add feeder topology and graph-distance constraints.
- Add voltage/current phasors, phase imbalance, breaker status and weather/load context.
- Evaluate HDBSCAN or spatiotemporal DBSCAN as a research comparison, while retaining DBSCAN as the primary method.
- Add confidence ranking based on sensor count, anomaly severity and temporal persistence.
