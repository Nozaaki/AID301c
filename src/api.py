import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from .predict import load_model, predict_one
from .logger import log_prediction

class PredictRequest(BaseModel):
    country_name: str
    age: float
    num_streams: float
    subscriber_type: str

class PredictAllRequest(BaseModel):
    age: float
    num_streams: float
    subscriber_type: str
    countries: Optional[List[str]] = None


def create_app(model_path=None, log_path=None):
    base = Path(__file__).resolve().parents[1]
    model_path = Path(model_path or os.getenv("MODEL_PATH", base / "models/final_model.joblib"))
    log_path = Path(log_path or os.getenv("PREDICTION_LOG", base / "logs/predictions.csv"))
    app = FastAPI(title="AAVAiL Churn API")
    model = load_model(model_path)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def predict(req: PredictRequest):
        payload = req.model_dump()
        try:
            result = predict_one(model, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        log_prediction(log_path, payload["country_name"], result["churn_prediction"], result["churn_probability"])
        return result

    @app.post("/predict/all-countries")
    def predict_all(req: PredictAllRequest):
        countries = req.countries or ["united_states", "singapore", "united_kingdom", "canada", "australia"]
        results = {}
        for country in countries:
            payload = {
                "country_name": country,
                "age": req.age,
                "num_streams": req.num_streams,
                "subscriber_type": req.subscriber_type,
            }
            results[country] = predict_one(model, payload)
        return results

    return app

app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
