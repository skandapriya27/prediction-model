from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import ARTIFACT_DIR, CONFIG, DATA_DIR
from .data_loader import load_sales_data
from .features import build_feature_frame, get_feature_columns
from .models.arima_model import ARIMAModel
from .models.lstm_model import LSTMModel
from .models.prophet_model import ProphetModel
from .models.xgboost_model import XGBoostModel
from .utils import load_json, setup_logging

logger = setup_logging(__name__)
app = FastAPI(title="State-level Sales Forecast API", version="1.0.0")


class ForecastRequest(BaseModel):
    states: list[str]


class ForecastResponse(BaseModel):
    state: str
    forecasts: list[dict[str, Any]]


@lru_cache(maxsize=1)
def load_summary() -> dict:
    path = ARTIFACT_DIR / "model_summary.json"
    if not path.exists():
        raise FileNotFoundError("No model summary artifact found. Run training first.")
    return load_json(path)


def _slug_state(state: str) -> str:
    return state.replace(" ", "_").replace("/", "_").replace("\\", "_").lower()


def _load_saved_model(model_name: str, state: str):
    base_path = ARTIFACT_DIR / "models" / model_name
    if model_name == "lstm":
        path_dir = base_path / _slug_state(state)
        model_path = path_dir / "model.h5"
        scaler_path = path_dir / "scaler.pkl"
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(f"Missing LSTM artifact for {state}")
        service = LSTMModel(**CONFIG["training"]["lstm"])
        service.load_scaler(scaler_path)
        model = service.load_model(model_path)
        return service, model

    artifact_ext = ".pkl"
    path = base_path / f"{_slug_state(state)}{artifact_ext}"
    if not path.exists():
        raise FileNotFoundError(f"Missing model artifact for {model_name} {state}")
    if model_name == "arima":
        return ARIMAModel(
            order=tuple(CONFIG["training"]["arima"]["order"]),
            seasonal_order=tuple(CONFIG["training"]["arima"]["seasonal_order"]),
        ), ARIMAModel.load_model(path)
    if model_name == "prophet":
        return ProphetModel(**CONFIG["training"]["prophet"]), ProphetModel.load_model(path)
    if model_name == "xgboost":
        return XGBoostModel(
            params=CONFIG["training"]["xgboost"]["params"],
            early_stopping_rounds=CONFIG["training"]["xgboost"]["early_stopping_rounds"],
        ), joblib.load(path)
    raise ValueError(f"Unsupported model {model_name}")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "model": load_summary()["best_model"]}


@app.post("/forecast", response_model=list[ForecastResponse])
def forecast(request: ForecastRequest) -> list[ForecastResponse]:
    summary = load_summary()
    best_model = summary["best_model"]
    raw_df = load_sales_data(DATA_DIR / CONFIG["data"]["input_excel"])
    raw_df = raw_df.sort_values(["State", "Date"]).reset_index(drop=True)
    responses = []

    for state in request.states:
        state_history = raw_df[raw_df["State"] == state].copy()
        if state_history.empty:
            raise HTTPException(status_code=404, detail=f"State not found: {state}")

        state_history = state_history.rename(columns={"Date": "ds", "Total": "y"})
        state_history = state_history.reset_index(drop=True)

        service, fitted = _load_saved_model(best_model, state)
        if best_model == "arima":
            forecast_df = service.forecast(fitted, CONFIG["training"]["forecast_horizon"])
        elif best_model == "prophet":
            forecast_df = service.forecast(fitted, CONFIG["training"]["forecast_horizon"], state_history["ds"].max())
        elif best_model == "xgboost":
            features = build_feature_frame(state_history)
            forecast_df = service.forecast(fitted, features, CONFIG["training"]["forecast_horizon"])
        elif best_model == "lstm":
            features = build_feature_frame(state_history)
            forecast_df = service.forecast(
                fitted,
                features,
                CONFIG["training"]["forecast_horizon"],
                ["y"] + get_feature_columns(),
            )
        else:
            raise HTTPException(status_code=500, detail="Best model is not supported")

        forecasts = [
            {
                "ds": row["ds"].strftime("%Y-%m-%d") if hasattr(row["ds"], "strftime") else row["ds"],
                "yhat": float(row["yhat"]),
                "yhat_lower": float(row["yhat_lower"]) if row["yhat_lower"] is not None else None,
                "yhat_upper": float(row["yhat_upper"]) if row["yhat_upper"] is not None else None,
            }
            for _, row in forecast_df.iterrows()
        ]
        responses.append({"state": state, "forecasts": forecasts})

    return responses
