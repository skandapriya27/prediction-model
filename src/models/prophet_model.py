from pathlib import Path

import joblib
from prophet import Prophet

from ..utils import setup_logging

logger = setup_logging(__name__)


class ProphetModel:
    def __init__(
        self,
        changepoint_prior_scale: float = 0.05,
        seasonality_mode: str = "additive",
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = True,
        daily_seasonality: bool = False,
    ):
        self.params = {
            "changepoint_prior_scale": changepoint_prior_scale,
            "seasonality_mode": seasonality_mode,
            "yearly_seasonality": yearly_seasonality,
            "weekly_seasonality": weekly_seasonality,
            "daily_seasonality": daily_seasonality,
        }

    def fit(self, train_df):
        model = Prophet(**self.params)
        model.fit(train_df[["ds", "y"]])
        logger.info("Fitted Prophet model")
        return model

    def forecast(self, model, steps: int, last_date):
        future = model.make_future_dataframe(periods=steps, freq="D")
        forecast = model.predict(future)
        forecast = forecast.loc[forecast["ds"] > last_date, ["ds", "yhat", "yhat_lower", "yhat_upper"]]
        return forecast.reset_index(drop=True)

    @staticmethod
    def save_model(model, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)

    @staticmethod
    def load_model(path: Path):
        return joblib.load(path)
