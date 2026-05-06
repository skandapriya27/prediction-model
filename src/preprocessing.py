import pandas as pd
from .utils import setup_logging

logger = setup_logging(__name__)


def expand_date_index(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for state, group in df.groupby("State", sort=False):
        group = group.set_index("Date").sort_index()
        full_index = pd.date_range(group.index.min(), group.index.max(), freq="D")
        group = group.reindex(full_index)
        group["State"] = state
        group["Category"] = group["Category"].ffill().bfill().fillna("Beverages")
        group["Total"] = group["Total"].interpolate(method="time", limit_direction="both")
        group["Total"] = group["Total"].fillna(0.0)
        group = group.reset_index().rename(columns={"index": "Date"})
        records.append(group)
    result = pd.concat(records, ignore_index=True)
    logger.info("Expanded dates to full daily timeline with %d rows", len(result))
    return result


def prepare_targets(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result = result.rename(columns={"Date": "ds", "Total": "y"})
    result["ds"] = pd.to_datetime(result["ds"])
    result = result.sort_values(["State", "ds"]).reset_index(drop=True)
    return result[["State", "ds", "y", "Category"]]


def train_validation_split(df: pd.DataFrame, validation_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_parts = []
    val_parts = []
    for state, group in df.groupby("State", sort=False):
        cutoff = group["ds"].max() - pd.Timedelta(days=validation_days)
        train = group[group["ds"] <= cutoff].copy()
        val = group[group["ds"] > cutoff].copy()
        if len(val) < validation_days:
            logger.warning("State %s has fewer than %d validation days", state, validation_days)
        train_parts.append(train)
        val_parts.append(val)
    return pd.concat(train_parts, ignore_index=True), pd.concat(val_parts, ignore_index=True)
