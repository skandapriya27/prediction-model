from pathlib import Path
import logging

import pandas as pd

from .config import ARTIFACT_DIR, CONFIG
from .data_loader import load_sales_data
from .evaluate import compare_models, compute_metrics
from .features import build_feature_frame, get_feature_columns
from .models.arima_model import ARIMAModel
from .models.lstm_model import LSTMModel
from .models.prophet_model import ProphetModel
from .models.xgboost_model import XGBoostModel
from .preprocessing import expand_date_index, prepare_targets, train_validation_split
from .utils import ensure_dir, save_json, setup_logging

logger = setup_logging(__name__)


def _slug_state(state: str) -> str:
    return state.replace(" ", "_").replace("/", "_").replace("\\", "_").lower()


def _save_model_artifact(model_obj, fitted_model, path: Path, scaler=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model_obj, LSTMModel):
        model_obj.save_model(fitted_model, path / "model.h5")
        model_obj.save_scaler(path / "scaler.pkl")
    else:
        model_obj.save_model(fitted_model, path)


def train_all_models(source_path: str | None = None) -> dict:
    df = load_sales_data(source_path)
    df = expand_date_index(df)
    df = prepare_targets(df)
    train_df, val_df = train_validation_split(df, CONFIG["training"]["validation_days"])

    metrics_by_model = {"arima": [], "prophet": [], "xgboost": [], "lstm": []}
    states = sorted(df["State"].unique())
    ensure_dir(ARTIFACT_DIR)
    model_dir = ARTIFACT_DIR / "models"

    # Save per-state models for API use
    ensure_dir(model_dir)

    for state in states:
        state_train = train_df[train_df["State"] == state].copy().reset_index(drop=True)
        state_val = val_df[val_df["State"] == state].copy().reset_index(drop=True)
        if state_train.empty or state_val.empty:
            logger.warning("Skipping state %s because train or validation set is empty", state)
            continue

        logger.info("Training models for state %s", state)
        features_train = build_feature_frame(state_train)
        features_val = build_feature_frame(state_val)
        model_metrics = {}

        # ARIMA/SARIMA
        arima = ARIMAModel(
            order=tuple(CONFIG["training"]["arima"]["order"]),
            seasonal_order=tuple(CONFIG["training"]["arima"]["seasonal_order"]),
        )
        arima_fit = arima.fit(state_train["y"])
        arima_forecast = arima.forecast(arima_fit, len(state_val))
        arima_forecast["ds"] = state_val["ds"].values
        _save_model_artifact(arima, arima_fit, model_dir / "arima" / f"{_slug_state(state)}.pkl")
        state_metrics = compute_metrics(state_val["y"], arima_forecast["yhat"])
        metrics_by_model["arima"].append(state_metrics)
        model_metrics["arima"] = state_metrics

        # Prophet
        prophet = ProphetModel(**CONFIG["training"]["prophet"])
        prophet_fit = prophet.fit(state_train)
        prophet_forecast = prophet.forecast(prophet_fit, len(state_val), state_train["ds"].max())
        prophet_forecast["ds"] = state_val["ds"].values
        _save_model_artifact(prophet, prophet_fit, model_dir / "prophet" / f"{_slug_state(state)}.pkl")
        state_metrics = compute_metrics(state_val["y"], prophet_forecast["yhat"])
        metrics_by_model["prophet"].append(state_metrics)
        model_metrics["prophet"] = state_metrics

        # XGBoost
        xgb_model = XGBoostModel(
            params=CONFIG["training"]["xgboost"]["params"],
            early_stopping_rounds=CONFIG["training"]["xgboost"]["early_stopping_rounds"],
        )
        xgb_fit = xgb_model.fit(features_train, features_val)
        xgb_forecast = xgb_model.forecast(xgb_fit, features_train, len(state_val))
        xgb_forecast["ds"] = state_val["ds"].values
        _save_model_artifact(xgb_model, xgb_fit, model_dir / "xgboost" / f"{_slug_state(state)}.pkl")
        state_metrics = compute_metrics(state_val["y"], xgb_forecast["yhat"])
        metrics_by_model["xgboost"].append(state_metrics)
        model_metrics["xgboost"] = state_metrics

        # LSTM
        lstm_model = LSTMModel(**CONFIG["training"]["lstm"])
        lstm_fit = lstm_model.fit(features_train, features_val, ["y"] + get_feature_columns())
        lstm_forecast = lstm_model.forecast(lstm_fit, features_train, len(state_val), ["y"] + get_feature_columns())
        lstm_forecast["ds"] = state_val["ds"].values
        _save_model_artifact(lstm_model, lstm_fit, model_dir / "lstm" / _slug_state(state))
        state_metrics = compute_metrics(state_val["y"], lstm_forecast["yhat"])
        metrics_by_model["lstm"].append(state_metrics)
        model_metrics["lstm"] = state_metrics

        logger.info("Completed training for state %s", state)

    summary = {
        "states": states,
        "metrics": {
            model: {
                "rmse": float(
                    pd.DataFrame(metrics_by_model[model])["rmse"].mean()
                ),
                "mae": float(
                    pd.DataFrame(metrics_by_model[model])["mae"].mean()
                ),
                "mape": float(
                    pd.DataFrame(metrics_by_model[model])["mape"].mean()
                ),
            }
            for model in metrics_by_model
        },
    }
    summary["best_model"] = min(summary["metrics"].items(), key=lambda item: item[1]["rmse"])[0]

    save_json(ARTIFACT_DIR / "model_summary.json", summary)
    logger.info("Saved model summary to artifacts/model_summary.json")
    logger.info("Best model selected: %s", summary["best_model"])
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_all_models()
