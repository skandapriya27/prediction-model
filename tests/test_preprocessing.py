import pandas as pd

from src.preprocessing import expand_date_index, prepare_targets, train_validation_split


def test_expand_date_index_fills_missing_days():
    df = pd.DataFrame(
        {
            "State": ["A", "A"],
            "Date": ["2022-01-01", "2022-01-03"],
            "Total": [10.0, 20.0],
            "Category": ["Beverages", "Beverages"],
        }
    )
    df["Date"] = pd.to_datetime(df["Date"])
    expanded = expand_date_index(df)
    assert len(expanded) == 3
    assert expanded.loc[expanded["Date"] == pd.Timestamp("2022-01-02"), "Total"].iloc[0] == 15.0


def test_train_validation_split_splits_by_time():
    dates = pd.date_range("2022-01-01", periods=10, freq="D")
    df = pd.DataFrame(
        {
            "State": ["A"] * len(dates),
            "ds": dates,
            "y": range(len(dates)),
            "Category": ["Beverages"] * len(dates),
        }
    )
    train, val = train_validation_split(df, validation_days=3)
    assert train["ds"].max() == pd.Timestamp("2022-01-07")
    assert len(val) == 3
    assert val["ds"].min() == pd.Timestamp("2022-01-08")
