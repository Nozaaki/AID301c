from pathlib import Path
import json
import pandas as pd


def summarize_prediction_log(log_path, output_path=None):
    log_path = Path(log_path)
    if not log_path.exists():
        summary = {"predictions": 0, "mean_predicted_churn_probability": None, "by_country": {}}
    else:
        df = pd.read_csv(log_path)
        by_country = df.groupby("country")["probability"].agg(["count", "mean"]).round(4)
        summary = {
            "predictions": int(len(df)),
            "mean_predicted_churn_probability": float(df["probability"].mean()) if len(df) else None,
            "by_country": by_country.to_dict(orient="index"),
        }
    if output_path:
        Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    print(summarize_prediction_log(base / "logs/predictions.csv", base / "logs/monitoring_summary.json"))
