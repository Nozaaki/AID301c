import joblib
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression


@pytest.fixture
def test_model_path(tmp_path):
    X = pd.DataFrame({
        "country_name": ["singapore", "united_states", "singapore", "united_states", "canada", "australia"],
        "age": [30, 40, 50, 28, 42, 36],
        "num_streams": [8, 30, 12, 32, 25, 23],
        "subscriber_type": ["basic", "premium", "basic", "family", "premium", "family"],
    })
    y = [1, 0, 1, 0, 0, 0]
    pre = ColumnTransformer([
        ("num", StandardScaler(), ["age", "num_streams"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["country_name", "subscriber_type"]),
    ])
    model = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=500))])
    model.fit(X, y)
    path = tmp_path / "isolated_test_model.joblib"
    joblib.dump(model, path)
    return path
