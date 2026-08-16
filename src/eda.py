from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt


def create_visualizations(data_path, ingestion_report_path, figure_dir):
    df = pd.read_csv(data_path)
    figdir = Path(figure_dir); figdir.mkdir(parents=True, exist_ok=True)
    report = json.loads(Path(ingestion_report_path).read_text(encoding="utf-8"))

    # Missing values before/after ingestion
    before = pd.Series(report["missing_before"], dtype=float)
    after = pd.Series(report["missing_after"], dtype=float).reindex(before.index).fillna(0)
    miss = pd.DataFrame({"Before cleaning": before, "After cleaning": after})
    ax = miss.plot(kind="bar", figsize=(8,4.5))
    ax.set_title("Missing values before and after ingestion")
    ax.set_ylabel("Missing values")
    plt.tight_layout(); plt.savefig(figdir / "missing_values_summary.png", dpi=160); plt.close()

    # Churn by country
    churn_country = df.groupby("country_name")["churn"].mean().sort_values(ascending=False)
    ax = churn_country.plot(kind="bar", figsize=(8,4.5))
    ax.set_title("Customer churn rate by country")
    ax.set_ylabel("Churn rate")
    plt.tight_layout(); plt.savefig(figdir / "churn_by_country.png", dpi=160); plt.close()

    # Singapore vs US engagement
    focus = df[df["country_name"].isin(["singapore", "united_states"])].copy()
    summary = focus.groupby(["country_name", "churn"])["num_streams"].mean().unstack()
    ax = summary.plot(kind="bar", figsize=(8,4.5))
    ax.set_title("Average streams by churn status: Singapore vs United States")
    ax.set_ylabel("Average number of streams")
    ax.legend(["Retained", "Churned"], title="Status")
    plt.tight_layout(); plt.savefig(figdir / "engagement_singapore_us.png", dpi=160); plt.close()

    # Subscriber type churn in Singapore and US
    type_summary = (focus.groupby(["country_name", "subscriber_type"])["churn"].mean().unstack())
    ax = type_summary.plot(kind="bar", figsize=(8,4.5))
    ax.set_title("Churn by subscriber type: Singapore vs United States")
    ax.set_ylabel("Churn rate")
    plt.tight_layout(); plt.savefig(figdir / "subscriber_type_singapore_us.png", dpi=160); plt.close()

    # Investigation table
    table = focus.groupby("country_name").agg(
        customers=("customer_id", "count"),
        churn_rate=("churn", "mean"),
        avg_streams=("num_streams", "mean"),
        avg_age=("age", "mean"),
    ).round(3)
    table.to_csv(figdir / "singapore_us_summary.csv")
    return table


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    print(create_visualizations(
        base / "data/processed/aavail_customers_clean.csv",
        base / "data/processed/ingestion_report.json",
        base / "figures"
    ))
