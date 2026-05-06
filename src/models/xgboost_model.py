from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ..features import build_feature_frame, get_feature_columns
from ..utils import setup_logging

logger = setup_logging(__name__)


class XGBoostModel:
    def __init__(self, params: dict, early_stopping_rounds: int = 20):
        self.params = params
        self.early_stopping_rounds = early_stopping_rounds

    def fit(self, train_df: pd.DataFrame, valid_df: pd.DataFrame) -> xgb.XGBRegressor:
        features = get_feature_columns()
        X_train = train_df[features]
        y_train = train_df["y"]
        X_valid = valid_df[features]
        y_valid = valid_df["y"]

        model = xgb.XGBRegressor(**self.params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            early_stopping_rounds=self.early_stopping_rounds,
            verbose=False,
        )
        logger.info("Trained XGBoost model")
        return model

    def forecast(self, model: xgb.XGBRegressor, history: pd.DataFrame, steps: int) -> pd.DataFrame:
        features = get_feature_columns()
        history = history.copy().reset_index(drop=True)
        predictions = []
        last_date = history["ds"].max()
        state = history.loc[0, "State"]
        for offset in range(1, steps + 1):
            next_date = last_date + pd.Timedelta(days=offset)
            history = pd.concat(
                [history, pd.DataFrame([{"State": state, "ds": next_date, "y": np.nan}])],
                ignore_index=True,
            )
            feature_history = build_feature_frame(history)
            row_features = feature_history.iloc[-1:][features].fillna(0.0)
            pred = model.predict(row_features)
            history.loc[history.index[-1], "y"] = float(pred[0])
            predictions.append(
                {"ds": next_date, "yhat": float(pred[0]), "yhat_lower": None, "yhat_upper": None}
            )
        return pd.DataFrame(predictions)

    @staticmethod
    def save_model(model, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)

    @staticmethod
    def load_model(path: Path):
        return joblib.load(path)
