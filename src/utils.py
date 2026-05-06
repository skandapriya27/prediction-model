import json
import logging
from pathlib import Path
from typing import Dict


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(level: str = "INFO") -> logging.Logger:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=getattr(logging, level.upper(), logging.INFO),
    )
    return logging.getLogger("prediction_model")


def save_json(path: Path, data: Dict) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def mae(y_true, y_pred):
    return float((abs(y_true - y_pred)).mean())


def rmse(y_true, y_pred):
    return float(((y_true - y_pred) ** 2).mean() ** 0.5)


def mape(y_true, y_pred):
    y_true_safe = y_true.copy()
    y_true_safe[y_true_safe == 0] = 1e-8
    return float((abs((y_true - y_pred) / y_true_safe)).mean() * 100)
