from pathlib import Path

import joblib
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..utils import setup_logging

logger = setup_logging(__name__)


class ARIMAModel:
    def __init__(self, order: tuple[int, int, int], seasonal_order: tuple[int, int, int, int]):
        self.order = order
        self.seasonal_order = seasonal_order

    def fit(self, series):
        model = SARIMAX(
            series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False)
        logger.info("Fitted ARIMA/SARIMA model")
        return fitted

    def forecast(self, fitted_model, steps: int):
        preds = fitted_model.get_forecast(steps=steps)
        summary = preds.summary_frame(alpha=0.05)
        return summary[["mean", "mean_ci_lower", "mean_ci_upper"]].rename(
            columns={"mean": "yhat", "mean_ci_lower": "yhat_lower", "mean_ci_upper": "yhat_upper"}
        )

    @staticmethod
    def save_model(model, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)

    @staticmethod
    def load_model(path: Path):
        return joblib.load(path)
