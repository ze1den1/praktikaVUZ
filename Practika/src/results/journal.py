import csv, json
from pathlib import Path
from datetime import datetime, timezone

FIELDS = [
    "run_id", "timestamp_utc", "experiment", "method", "condition",
    "seed", "status", "metric_json", "error"
]

def append_run(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDS})

def make_record(run_id, experiment, method, condition, seed, status,
                metrics=None, error=""):
    return {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "method": method,
        "condition": condition,
        "seed": seed,
        "status": status,
        "metric_json": json.dumps(metrics or {}, ensure_ascii=False),
        "error": error,
    }
