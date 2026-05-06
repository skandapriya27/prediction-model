# Production-ready Time Series Forecasting System

This repository contains a complete production-style forecasting system for state-level daily beverage sales. It trains four forecasting models, selects the best performer using validation metrics, and exposes an inference API through FastAPI.

## What is included

- `src/` - Python modules for data ingestion, preprocessing, feature engineering, modeling, evaluation, and API serving.
- `config.yaml` - configuration for dataset paths, model hyperparameters, and training settings.
- `requirements.txt` - Python dependencies.
- `scripts/generate_sample_data.py` - creates a synthetic sample dataset to validate the pipeline locally.
- `tests/` - unit and integration tests for key pipeline components.

## Problem statement

The system forecasts the next 8 weeks of daily sales for each state based on historical beverage transactions. It is designed to handle:

- missing dates in the daily timeline,
- missing sales values,
- state-level seasonality,
- trend and holiday effects,
- model comparison and automatic selection.

## Data preprocessing

The pipeline performs:

- Excel or CSV ingestion with schema validation,
- date parsing and state normalization,
- daily timeline expansion per state,
- interpolation and forward/backward fill for sales gaps,
- target preparation for modeling.

### Missing values and date handling

- Missing dates are expanded into a complete daily timeline for each state.
- Missing `Total` values are interpolated by time and then filled with zeros if values remain missing.
- State names are preserved for per-state modeling.

## Feature engineering

For applicable models, the pipeline builds:

- lag features: `lag_1`, `lag_7`, `lag_30`,
- rolling features: mean and std for 7-day and 30-day windows,
- temporal features: day of week, month, day of month, ISO week,
- holiday flags using US federal and state holidays where available.

## Models implemented

The system trains and evaluates four model classes:

1. ARIMA/SARIMA
2. Facebook Prophet
3. XGBoost with engineered lag features
4. LSTM deep learning with sequential windowing

Each model is trained independently using a time-based train/validation split and evaluated using:

- MAE
- RMSE
- MAPE

## Model selection

The best model is chosen automatically based on average RMSE across states and saved to `artifacts/model_summary.json`.

## API endpoints

The FastAPI service exposes:

- `GET /health` - health check and selected best model.
- `POST /forecast` - returns an 8-week forecast for requested states.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"states": ["California", "Texas"]}'
```

Example response:

```json
[
  {
    "state": "California",
    "forecasts": [
      {"ds": "2023-01-01", "yhat": 1234.5, "yhat_lower": null, "yhat_upper": null},
      ...
    ]
  }
]
```

## Local setup

1. Create a Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

2. Place the dataset file at:

```bash
data/Forecasting Case-Study.xlsx
```

or generate a sample dataset for pipeline validation:

```bash
python scripts/generate_sample_data.py
```

3. Train models:

```bash
python -m src.train
```

4. Run the API server:

```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

## Testing

Run the test suite with:

```bash
pytest
```

## Notes

- If the real Excel dataset is not available, the sample generator can create a synthetic dataset for development.
- The API loads saved model artifacts for low-latency inference.
- The system is designed with a clear package structure, model checkpointing, and configuration separation.

## Video walkthrough

A short 5-10 minute video should demonstrate:

- data loading and preprocessing,
- feature engineering steps,
- training and model comparison,
- API startup and live forecast request,
- the final model selection rationale.
