from pathlib import Path
import joblib
import pandas as pd

REQUIRED_FEATURES = ["country_name", "age", "num_streams", "subscriber_type"]


def load_model(model_path):
    return joblib.load(model_path)


def predict_one(model, payload):
    missing = [c for c in REQUIRED_FEATURES if c not in payload]
    if missing:
        raise ValueError(f"Missing prediction fields: {missing}")
    row = pd.DataFrame([{c: payload[c] for c in REQUIRED_FEATURES}])
    pred = int(model.predict(row)[0])
    prob = float(model.predict_proba(row)[0, 1]) if hasattr(model, "predict_proba") else float(pred)
    return {"churn_prediction": pred, "churn_probability": prob}
