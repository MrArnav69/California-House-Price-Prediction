# California House Price Prediction

An end-to-end machine learning pipeline that predicts median house values in California districts using the 1990 census dataset. Structured as a modular, production-ready project with a containerized REST API.

## Project Structure

```
├── api/                    # FastAPI application
│   └── app.py              # Prediction endpoints
├── data/
│   ├── raw/                # Original housing.csv
│   └── processed/          # (ready for cached transforms)
├── models/
│   └── model.joblib        # Trained RandomForest pipeline
├── notebooks/
│   └── 01-eda-and-modeling.ipynb
├── src/
│   ├── data/
│   │   ├── load_data.py        # Data fetching and loading
│   │   └── make_dataset.py     # Stratified train/test split
│   ├── features/
│   │   └── build_features.py   # Preprocessing pipelines and custom transformers
│   ├── models/
│   │   └── train_model.py      # Training, CV, hyperparameter search
│   └── visualization/
│       └── visualize.py        # EDA plotting helpers
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Pipeline

| Step | Description |
|------|-------------|
| **Imputation** | Missing numerical values → median; missing categorical → most frequent |
| **Feature engineering** | Ratio features (rooms/house, bedrooms/rooms, people/house), log transforms |
| **Geospatial** | RBF kernel similarity to KMeans cluster centers (latitude, longitude) |
| **Encoding** | One-hot encoding for `ocean_proximity` |
| **Scaling** | StandardScaler on all numerical features |
| **Model** | RandomForestRegressor (200 trees, tuned) |

## Performance

| Metric | Value |
|--------|-------|
| Train RMSE | $16,293 |
| Test RMSE | $44,628 |

## API

```bash
# Start the server
uvicorn api.app:app --reload

# Predict
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "longitude": -122.23,
    "latitude": 37.88,
    "housing_median_age": 41.0,
    "total_rooms": 880.0,
    "total_bedrooms": 129.0,
    "population": 322.0,
    "households": 126.0,
    "median_income": 8.3252,
    "ocean_proximity": "NEAR BAY"
  }'
```

Interactive docs at [http://localhost:8000/docs](http://localhost:8000/docs).

### Docker

```bash
docker compose up --build
```

## Dataset

The [California housing dataset](https://github.com/ageron/data/raw/main/housing.tgz) contains 20,640 district-level records from the 1990 U.S. census with 9 features:

- `longitude`, `latitude` — geographic coordinates
- `housing_median_age` — median age of houses
- `total_rooms`, `total_bedrooms` — room counts
- `population`, `households` — district population and families
- `median_income` — income in tens of thousands of USD
- `ocean_proximity` — categorical: `<1H OCEAN`, `INLAND`, `ISLAND`, `NEAR BAY`, `NEAR OCEAN`
- **Target:** `median_house_value` (USD)

## Requirements

Python 3.10+ with packages from `requirements.txt`.
