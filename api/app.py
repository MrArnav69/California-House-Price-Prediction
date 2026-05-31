import joblib
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

app = FastAPI(
    title="California House Price Prediction API",
    description="Predict median house values in California districts.",
    version="1.0.0",
)

model_path = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
if not model_path.is_file():
    raise RuntimeError(f"Model not found at {model_path}. Train and save it first.")

model = joblib.load(model_path)

OCEAN_PROXIMITY_VALUES = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]


class HouseFeatures(BaseModel):
    longitude: float = Field(..., description="Longitude coordinate")
    latitude: float = Field(..., description="Latitude coordinate")
    housing_median_age: float = Field(..., description="Median age of houses in the district")
    total_rooms: float = Field(..., description="Total number of rooms")
    total_bedrooms: float = Field(..., description="Total number of bedrooms")
    population: float = Field(..., description="District population")
    households: float = Field(..., description="Number of households")
    median_income: float = Field(..., description="Median income in the district")
    ocean_proximity: Literal["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"] = Field(
        ..., description="Proximity to the ocean"
    )


class PredictionResult(BaseModel):
    predicted_median_house_value: float = Field(..., alias="predicted_median_house_value")
    currency: str = "USD"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResult)
def predict(features: HouseFeatures):
    df = pd.DataFrame([{
        "longitude": features.longitude,
        "latitude": features.latitude,
        "housing_median_age": features.housing_median_age,
        "total_rooms": features.total_rooms,
        "total_bedrooms": features.total_bedrooms,
        "population": features.population,
        "households": features.households,
        "median_income": features.median_income,
        "ocean_proximity": features.ocean_proximity,
    }])
    try:
        pred = model.predict(df)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return PredictionResult(predicted_median_house_value=round(float(pred), 2))


@app.get("/ocean-proximity-options")
def ocean_proximity_options():
    return {"values": OCEAN_PROXIMITY_VALUES}
