from pathlib import Path
from datetime import datetime, timezone
import csv

FIELDS = ["timestamp", "country", "prediction", "probability"]


def log_prediction(path, country, prediction, probability):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "country": country,
            "prediction": int(prediction),
            "probability": float(probability),
        })
