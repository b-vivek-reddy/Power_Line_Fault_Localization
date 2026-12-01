import json
from pathlib import Path
from src.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent
result = run_pipeline(
    ROOT / "data" / "sensor_data.csv",
    ROOT / "data" / "maintenance_reports.csv"
)
out = ROOT / "outputs"
out.mkdir(exist_ok=True)
result["anomalies"].to_csv(out / "anomalies.csv", index=False)
result["clustered_anomalies"].to_csv(out / "clustered_anomalies.csv", index=False)
result["fault_zones"].to_csv(out / "predicted_fault_zones.csv", index=False)
result["matches"].to_csv(out / "validation_matches.csv", index=False)
(out / "metrics.json").write_text(json.dumps(result["metrics"], indent=2, default=str))
print("Pipeline completed.")
print(json.dumps(result["metrics"], indent=2, default=str))
print(f"Outputs saved to: {out}")
