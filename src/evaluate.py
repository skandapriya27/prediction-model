from typing import Dict

import numpy as np
import pandas as pd

from .utils import mae, mape, rmse, setup_logging

logger = setup_logging(__name__)


def compute_metrics(actual: pd.Series, predicted: pd.Series) -> Dict[str, float]:
    return {
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mape": mape(actual, predicted),
    }


def compare_models(forecasts: dict[str, pd.DataFrame], validation: pd.DataFrame) -> dict[str, dict[str, float]]:
    metrics = {}
    for model_name, forecast_df in forecasts.items():
        merged = validation.merge(forecast_df[["ds", "yhat"]], on="ds", how="left")
        merged = merged.dropna(subset=["yhat"])
        if merged.empty:
            logger.warning("No validation overlap for model %s", model_name)
            continue
        metrics[model_name] = compute_metrics(merged["y"], merged["yhat"])
    return metrics
