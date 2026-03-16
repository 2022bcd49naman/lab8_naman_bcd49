from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from pathlib import Path


class HousingFeatures(BaseModel):
    longitude: float
    latitude: float
    housing_median_age: float
    total_rooms: float
    total_bedrooms: float
    population: float
    households: float
    median_income: float


app = FastAPI(title="California Housing Price Predictor")


def load_model():
    model_path = Path("model.joblib")
    if not model_path.exists():
        raise RuntimeError("Model file model.joblib not found. Run training first.")
    return joblib.load(model_path)


@app.get("/")
def root():
    return {"message": "California Housing Price Prediction API. Use /predict endpoint."}


@app.post("/predict")
def predict(features: HousingFeatures):
    model = load_model()
    X = np.array(
        [
            [
                features.longitude,
                features.latitude,
                features.housing_median_age,
                features.total_rooms,
                features.total_bedrooms,
                features.population,
                features.households,
                features.median_income,
            ]
        ]
    )
    pred = model.predict(X)[0]
    return {"predicted_price": float(pred)}


