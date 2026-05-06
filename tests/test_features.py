import pandas as pd

from src.features import build_feature_frame, get_feature_columns


def test_build_feature_frame_generates_expected_columns():
    data = pd.DataFrame(
        {
            "State": ["A"] * 35,
            "ds": pd.date_range("2022-01-01", periods=35, freq="D"),
            "y": [100.0 + i for i in range(35)],
        }
    )
    features = build_feature_frame(data)
    expected = set(get_feature_columns())
    assert expected.issubset(set(features.columns))
    assert features["lag_1"].iloc[1] == 100.0
    assert features["lag_7"].iloc[7] == 100.0
    assert features["roll_mean_7"].iloc[7] == float(sum(range(100, 107)) / 7)


def test_feature_frame_handles_holiday_flags():
    data = pd.DataFrame(
        {
            "State": ["California"] * 3,
            "ds": pd.to_datetime(["2022-12-24", "2022-12-25", "2022-12-26"]),
            "y": [100.0, 110.0, 120.0],
        }
    )
    features = build_feature_frame(data)
    assert "is_holiday" in features.columns
    assert features[features["ds"] == pd.Timestamp("2022-12-25")]["is_holiday"].iloc[0] == 1
