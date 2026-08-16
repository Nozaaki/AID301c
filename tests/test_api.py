from fastapi.testclient import TestClient
from src.api import create_app


def test_api_health_and_country_predictions(tmp_path, test_model_path):
    app = create_app(test_model_path, tmp_path / "api_test_log.csv")
    client = TestClient(app)
    assert client.get("/health").status_code == 200

    payload = {
        "country_name": "singapore",
        "age": 31,
        "num_streams": 10,
        "subscriber_type": "basic",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "churn_probability" in response.json()

    response = client.post("/predict/all-countries", json={
        "age": 31,
        "num_streams": 10,
        "subscriber_type": "basic",
        "countries": ["singapore", "united_states"],
    })
    assert response.status_code == 200
    assert set(response.json()) == {"singapore", "united_states"}
