from src.predict import load_model, predict_one


def test_model_prediction_shape_and_range(test_model_path):
    model = load_model(test_model_path)
    result = predict_one(model, {
        "country_name": "singapore",
        "age": 35,
        "num_streams": 12,
        "subscriber_type": "basic",
    })
    assert result["churn_prediction"] in [0, 1]
    assert 0.0 <= result["churn_probability"] <= 1.0
