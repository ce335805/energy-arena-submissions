"""
Model 01 — seasonal naive.

    ŷ_D = S₇ x  =  Y[D−7, :]          "same weekday last week"
"""

from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.backtest import run  # noqa: E402

NAME = "01 seasonal naive (D−7)"


def forecast(history: pd.DataFrame, target_day: date) -> np.ndarray:
    return history.loc[target_day - timedelta(days=7)].to_numpy()


if __name__ == "__main__":
    run(forecast, NAME, Path(__file__).parent)
