"""
Walk-forward (rolling-origin) backtest.

For every test day D we pretend it is the day before D at the deadline and only
hand the model the information it would have had then:

    information set I_D = { Y[d, :] : d ≤ D − 2 }      (complete days only)

Day D−1 is still in progress at the 18:00 deadline (SMARD lags a few hours),
so we conservatively drop it. The model is (re)fitted inside `forecast` on I_D
only, then scored on Y[D, :], which it has never seen. Leakage is impossible by
construction because the future rows are simply not passed in.

A model is any function:   forecast(history: DataFrame, target_day: date) -> array(96)
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .data import load_series, slot_timestamps, to_daily_matrix
from .plotting import plot_backtest

Forecaster = Callable[[pd.DataFrame, date], np.ndarray]
INFO_LAG_DAYS = 2   # latest complete day available at the deadline is D−2


def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(e))))


def default_test_days(Y: pd.DataFrame, n_days: int) -> list[date]:
    complete = Y.dropna().index
    return list(complete[-n_days:])


def walk_forward(forecast: Forecaster, Y: pd.DataFrame, test_days: list[date]) -> pd.DataFrame:
    rows = []
    for D in test_days:
        history = Y.loc[: D - timedelta(days=INFO_LAG_DAYS)]
        y_hat = np.asarray(forecast(history, D), dtype=float)
        y = Y.loc[D].to_numpy()
        if y_hat.shape != (96,) or not np.isfinite(y_hat).all():
            raise ValueError(f"{D}: forecast must be 96 finite values, got shape {y_hat.shape}, "
                             f"{(~np.isfinite(y_hat)).sum()} non-finite")
        if not np.isfinite(y).all():
            raise ValueError(f"{D}: actuals incomplete, pick other test days")
        for k, ts in enumerate(slot_timestamps(D)):
            rows.append({"ts": ts, "day": D, "slot": k, "actual": y[k], "forecast": y_hat[k]})
    return pd.DataFrame(rows)


def run(forecast: Forecaster, name: str, out_dir: Path, n_test_days: int = 28,
        Y: pd.DataFrame | None = None, test_days: list[date] | None = None) -> pd.DataFrame:
    t0 = time.time()
    if Y is None:
        Y = to_daily_matrix(load_series())
    if test_days is None:
        test_days = default_test_days(Y, n_test_days)
    res = walk_forward(forecast, Y, test_days)
    res["error"] = res.forecast - res.actual

    daily = (res.groupby("day")
                .apply(lambda g: pd.Series({
                    "rmse": rmse(g.error), "mae": g.error.abs().mean(), "bias": g.error.mean()}),
                    include_groups=False))
    daily.index = pd.to_datetime(daily.index)
    daily["weekday"] = daily.index.strftime("%a")

    summary = {
        "model": name,
        "test_days": f"{test_days[0]} .. {test_days[-1]} ({len(test_days)})",
        "rmse_pooled": rmse(res.error),                      # √(mean over all 96·n points)
        "rmse_last7": rmse(res[res.day >= test_days[-7]].error),
        "mae": res.error.abs().mean(),
        "bias": res.error.mean(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "backtest_forecasts.csv", index=False)
    daily.to_csv(out_dir / "backtest_daily.csv")
    pd.DataFrame([summary]).to_csv(out_dir / "backtest_summary.csv", index=False)
    plot_backtest(res, daily, summary, out_dir / "backtest.png")

    print(f"\n{name}  —  walk-forward over {summary['test_days']}")
    print(f"  RMSE pooled : {summary['rmse_pooled']:8,.0f} MW")
    print(f"  RMSE last 7 : {summary['rmse_last7']:8,.0f} MW")
    print(f"  MAE         : {summary['mae']:8,.0f} MW")
    print(f"  bias        : {summary['bias']:+8,.0f} MW   (forecast − actual)")
    print("  per weekday RMSE:", daily.groupby("weekday", sort=False).rmse.mean().round(0).to_dict())
    print(f"  saved to {out_dir}  ({time.time() - t0:.1f}s)")
    return res
