from datetime import date
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from .utils import setup_logging

logger = setup_logging(__name__)

STATE_ABBR = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
}


def get_state_abbreviation(state: str) -> str | None:
    if not isinstance(state, str):
        return None
    normalized = state.strip()
    if normalized.upper() in STATE_ABBR.values():
        return normalized.upper()
    return STATE_ABBR.get(normalized)


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day_of_week"] = df["ds"].dt.weekday
    df["month"] = df["ds"].dt.month
    df["day_of_month"] = df["ds"].dt.day
    df["week_of_year"] = df["ds"].dt.isocalendar().week.astype(int)
    return df


def add_holiday_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_holiday"] = 0
    for state, group in df.groupby("State", sort=False):
        state_abbr = get_state_abbreviation(state)
        calendar = holidays.US(state=state_abbr) if state_abbr else holidays.US()
        flags = group["ds"].dt.date.apply(lambda d: 1 if d in calendar else 0)
        df.loc[group.index, "is_holiday"] = flags
    return df


def create_lag_features(df: pd.DataFrame, lags=(1, 7, 30)) -> pd.DataFrame:
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby("State")["y"].shift(lag)
    return df


def create_rolling_features(df: pd.DataFrame, windows=(7, 30)) -> pd.DataFrame:
    df = df.copy()
    for window in windows:
        df[f"roll_mean_{window}"] = df.groupby("State")["y"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        df[f"roll_std_{window}"] = df.groupby("State")["y"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).std().fillna(0)
        )
    return df


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = create_temporal_features(df)
    df = add_holiday_flags(df)
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = df.fillna(0.0)
    return df


def get_feature_columns() -> list[str]:
    return [
        "lag_1",
        "lag_7",
        "lag_30",
        "roll_mean_7",
        "roll_std_7",
        "roll_mean_30",
        "roll_std_30",
        "day_of_week",
        "month",
        "day_of_month",
        "week_of_year",
        "is_holiday",
    ]
