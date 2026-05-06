from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import load_model

from ..features import build_feature_frame, get_feature_columns
from ..utils import setup_logging

logger = setup_logging(__name__)


class LSTMModel:
    def __init__(self, lookback: int = 30, epochs: int = 25, batch_size: int = 16, units: int = 64, dropout: float = 0.1):
        self.lookback = lookback
        self.epochs = epochs
        self.batch_size = batch_size
        self.units = units
        self.dropout = dropout
        self.scaler = MinMaxScaler()

    def _create_sequences(self, values: np.ndarray, target_index: int) -> tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(self.lookback, len(values)):
            X.append(values[i - self.lookback : i])
            y.append(values[i, target_index])
        return np.array(X), np.array(y)

    def _build_model(self, input_shape: tuple[int, int]) -> Sequential:
        model = Sequential(
            [
                LSTM(self.units, activation="tanh", input_shape=input_shape),
                Dropout(self.dropout),
                Dense(32, activation="relu"),
                Dense(1, activation="linear"),
            ]
        )
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        return model

    def fit(self, train_df: pd.DataFrame, valid_df: pd.DataFrame, feature_columns: list[str]):
        train_df = train_df.copy().sort_values("ds").reset_index(drop=True)
        self.scaler = MinMaxScaler()
        train_scaled = self.scaler.fit_transform(train_df[feature_columns])
        target_index = feature_columns.index("y")
        X_train, y_train = self._create_sequences(train_scaled, target_index)

        validation_reference = pd.concat([train_df.tail(self.lookback), valid_df], ignore_index=True).reset_index(drop=True)
        valid_scaled = self.scaler.transform(validation_reference[feature_columns])
        X_valid, y_valid = self._create_sequences(valid_scaled, target_index)

        model = self._build_model((X_train.shape[1], X_train.shape[2]))
        model.fit(
            X_train,
            y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=(X_valid, y_valid),
            verbose=0,
        )
        logger.info("Trained LSTM model")
        return model

    def forecast(self, model, history_df: pd.DataFrame, steps: int, feature_columns: list[str]) -> pd.DataFrame:
        history = history_df.copy().sort_values("ds").reset_index(drop=True)
        state = history.loc[0, "State"]
        predictions = []
        last_date = history["ds"].max()

        for offset in range(1, steps + 1):
            next_date = last_date + pd.Timedelta(days=offset)
            history = pd.concat(
                [history, pd.DataFrame([{"State": state, "ds": next_date, "y": np.nan}])],
                ignore_index=True,
            )
            feature_history = build_feature_frame(history)
            row_features = feature_history.iloc[-self.lookback :][feature_columns].fillna(0.0)
            if len(row_features) < self.lookback:
                raise ValueError("Not enough history to build LSTM sequence")
            scaled_sequence = self.scaler.transform(row_features)
            x_input = np.array([scaled_sequence])
            scaled_pred = model.predict(x_input, verbose=0)[0, 0]
            next_row = feature_history.iloc[-1].copy()
            next_scaled = np.array(next_row[feature_columns])[None, :]
            next_scaled[0, feature_columns.index("y")] = scaled_pred
            predicted = self.scaler.inverse_transform(next_scaled)[0, feature_columns.index("y")]
            history.loc[history.index[-1], "y"] = float(predicted)
            predictions.append(
                {"ds": next_date, "yhat": float(predicted), "yhat_lower": None, "yhat_upper": None}
            )
        return pd.DataFrame(predictions)

    def save_model(self, model, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(path))

    def load_model(self, path: Path):
        return load_model(str(path))

    def save_scaler(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, path)

    def load_scaler(self, path: Path):
        self.scaler = joblib.load(path)
        return self.scaler
