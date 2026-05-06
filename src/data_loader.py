from pathlib import Path
import pandas as pd

from .config import CONFIG, DATA_DIR
from .utils import setup_logging

logger = setup_logging(__name__)


REQUIRED_COLUMNS = {"State", "Date", "Total", "Category"}


def load_sales_data(path: Path | str | None = None) -> pd.DataFrame:
    source = Path(path) if path else DATA_DIR / CONFIG["data"]["input_excel"]
    if not source.exists():
        raise FileNotFoundError(
            f"Sales file not found at {source}. Please place the Excel dataset in the data folder or update config.yaml."
        )

    if source.suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(source, sheet_name=CONFIG["data"].get("raw_sheet_name", 0))
    elif source.suffix == ".csv":
        df = pd.read_csv(source)
    else:
        raise ValueError(f"Unsupported file format: {source.suffix}")

    if not REQUIRED_COLUMNS.issubset(set(df.columns)):
        missing = REQUIRED_COLUMNS - set(df.columns)
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.rename(columns={"Total": "Total", "Date": "Date", "State": "State", "Category": "Category"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "State"])
    df["State"] = df["State"].astype(str).str.strip()
    df["Category"] = df["Category"].fillna("Beverages").astype(str)
    df["Total"] = pd.to_numeric(df["Total"], errors="coerce")
    df = df.sort_values(["State", "Date"]).reset_index(drop=True)
    logger.info("Loaded sales dataset with %d rows and %d states", len(df), df["State"].nunique())
    return df
