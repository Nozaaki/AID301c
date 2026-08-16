from pathlib import Path
import json
import pandas as pd

REQUIRED_COLUMNS = [
    "customer_id", "country_name", "age", "num_streams",
    "subscriber_type", "is_subscriber"
]


def ingest_data(input_path, output_path=None, report_path=None):
    """Load, validate, clean and impute AAVAiL customer data.

    Numeric missing values are median-imputed. Categorical missing values are
    replaced with 'unknown'. Duplicate customer_id rows are removed.
    """
    df = pd.read_csv(input_path)
    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    report = {
        "input_rows": int(len(df)),
        "input_columns": list(df.columns),
        "missing_before": {k: int(v) for k, v in df.isna().sum().items()},
    }

    before = len(df)
    df = df.drop_duplicates(subset="customer_id", keep="first").copy()
    report["duplicate_rows_removed"] = int(before - len(df))

    for col in ["age", "num_streams"]:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    df["subscriber_type"] = df["subscriber_type"].fillna("unknown")
    df["country_name"] = df["country_name"].fillna("unknown")

    # Standardize labels and enforce simple types.
    df["country_name"] = df["country_name"].astype(str).str.strip().str.lower()
    df["subscriber_type"] = df["subscriber_type"].astype(str).str.strip().str.lower()
    df["is_subscriber"] = df["is_subscriber"].astype(int)
    df["churn"] = 1 - df["is_subscriber"]

    report["output_rows"] = int(len(df))
    report["missing_after"] = {k: int(v) for k, v in df.isna().sum().items()}
    report["columns_dropped"] = []
    report["columns_added"] = ["churn"]

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
    if report_path:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return df, report


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    df, report = ingest_data(
        base / "data/raw/aavail_customers.csv",
        base / "data/processed/aavail_customers_clean.csv",
        base / "data/processed/ingestion_report.json",
    )
    print(report)
