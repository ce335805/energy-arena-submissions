"""
Model 00 — naive (the Arena starter baseline for load).

    ŷ_D = S₂ x  =  Y[D−2, :]          "the day before yesterday, again"
"""

from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.backtest import run  # noqa: E402

NAME = "00 naive (D−2)"


def forecast(history: pd.DataFrame, target_day: date) -> np.ndarray:
    return history.loc[target_day - timedelta(days=2)].to_numpy()


if __name__ == "__main__":
    run(forecast, NAME, Path(__file__).parent)
