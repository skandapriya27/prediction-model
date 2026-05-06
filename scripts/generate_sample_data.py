from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STATES = ["California", "Texas", "Florida"]
START = "2021-01-01"
END = "2022-12-31"

np.random.seed(42)

rows = []
for state in STATES:
    dates = pd.date_range(START, END, freq="D")
    base = 1000 + 200 * np.sin(2 * np.pi * dates.dayofyear / 365)
    weekly = 50 * np.where(dates.weekday < 5, 1, 0.8)
    noise = np.random.normal(0, 30, len(dates))
    total = np.maximum(0, base + weekly + noise + np.random.rand(len(dates)) * 30)
    for date, value in zip(dates, total):
        rows.append({"State": state, "Date": date, "Total": float(round(value, 2)), "Category": "Beverages"})

sample_df = pd.DataFrame(rows)
sample_df.to_csv(OUTPUT_DIR / "sample_sales.csv", index=False)
sample_df.to_excel(OUTPUT_DIR / "sample_sales.xlsx", index=False)
print(f"Generated sample dataset with {len(sample_df)} rows at {OUTPUT_DIR}")
