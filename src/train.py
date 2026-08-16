from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier

FEATURES = ["country_name", "age", "num_streams", "subscriber_type"]
TARGET = "churn"


def _pipeline(model):
    num = ["age", "num_streams"]
    cat = ["country_name", "subscriber_type"]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def train_models(data_path, model_dir, figure_dir, metrics_path):
    df = pd.read_csv(data_path)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "baseline": _pipeline(DummyClassifier(strategy="most_frequent")),
        "logistic_regression": _pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
        "random_forest": _pipeline(RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")),
        "gradient_boosting": _pipeline(GradientBoostingClassifier(random_state=42)),
    }

    metrics = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, prob)
        else:
            auc = None
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": None if auc is None else float(auc),
        }
        fitted[name] = model

    candidate_names = [n for n in models if n != "baseline"]
    best_name = max(candidate_names, key=lambda n: metrics[n]["roc_auc"] or -1)

    model_dir = Path(model_dir); model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_name], model_dir / "final_model.joblib")
    joblib.dump(fitted["baseline"], model_dir / "baseline_model.joblib")

    figure_dir = Path(figure_dir); figure_dir.mkdir(parents=True, exist_ok=True)
    names = list(metrics)
    aucs = [metrics[n]["roc_auc"] if metrics[n]["roc_auc"] is not None else 0 for n in names]
    plt.figure(figsize=(8, 4.5))
    plt.bar(names, aucs)
    plt.ylabel("ROC AUC")
    plt.title("Model comparison: baseline vs candidate models")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(figure_dir / "model_comparison.png", dpi=160)
    plt.close()

    result = {"best_model": best_name, "metrics": metrics}
    Path(metrics_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    print(train_models(
        base / "data/processed/aavail_customers_clean.csv",
        base / "models", base / "figures", base / "models/metrics.json"
    ))
