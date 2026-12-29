"""
Model 03 — temperature + calendar only. NO past load as input.

A ladder of linear models, one ingredient at a time (k = slot 0..95, wd = weekday):

    A:  ŷ[D,k] = c + β·T[D,k]                                 temperature only
    B:  ŷ[D,k] = α_k + β·T[D,k]                               + time of day
    C:  ŷ[D,k] = α_k + γ_wd + β·T[D,k]                        + weekday
    D:  ŷ[D,k] = α_k + γ_wd + β·max(0, T_base − T[D,k])       heating degrees instead of T

α_k, γ_wd are one-hot dummies, i.e. a learned value per slot / per weekday.
All are fitted by OLS on the last TRAIN_DAYS days of the information set.
The headline model of this folder (the one compare.py sees) is D.

Caveat: T[D,·] is the near-observed temperature of the target day ("oracle"
forecast). Real day-ahead temperature forecasts add some error.
"""

from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.backtest import default_test_days, rmse, run, walk_forward  # noqa: E402
from shared.data import load_series, to_daily_matrix  # noqa: E402
from shared.plotting import BLUE, ORANGE, TEXT, TEXT2, style  # noqa: E402
from shared.weather import load_temperature, to_daily_matrix_temp  # noqa: E402

NAME = "03 temperature + calendar (no past load)"
TRAIN_DAYS = 365
T_BASE = 15.0  # °C, typical heating threshold in Germany

T = to_daily_matrix_temp(load_temperature())  # T[day, slot] in °C


def features(days: list[date], variant: str) -> np.ndarray:
    """Design matrix, one row per (day, slot): shape (len(days)·96, p)."""
    n = len(days) * 96
    temp = np.concatenate([T.loc[d].to_numpy() for d in days])
    slot = np.tile(np.arange(96), len(days))
    wd = np.repeat([d.weekday() for d in days], 96)
    cols = []
    if variant == "A":
        cols = [np.ones(n), temp]
    else:
        cols += [(slot == k).astype(float) for k in range(96)]          # α_k (also acts as intercept)
        if variant in ("C", "D"):
            cols += [(wd == j).astype(float) for j in range(1, 7)]       # γ_wd, Monday = reference
        cols.append(np.maximum(0.0, T_BASE - temp) if variant == "D" else temp)
    return np.column_stack(cols)


def make_forecast(variant: str):
    def forecast(history: pd.DataFrame, target_day: date) -> np.ndarray:
        days = [d for d in history.index[-TRAIN_DAYS:]
                if not history.loc[d].isna().any() and d in T.index and not T.loc[d].isna().any()]
        A = features(days, variant)
        b = np.concatenate([history.loc[d].to_numpy() for d in days])
        w, *_ = np.linalg.lstsq(A, b, rcond=None)
        forecast.last_w = w
        return features([target_day], variant) @ w
    return forecast


def scatter_plot(Y: pd.DataFrame, path: Path) -> None:
    """Daily mean load vs daily mean temperature: the 'physics' of load."""
    import matplotlib.pyplot as plt

    days = [d for d in Y.dropna().index[-3 * 365:] if d in T.index and not T.loc[d].isna().any()]
    load = Y.loc[days].mean(axis=1) / 1000
    temp = T.loc[days].mean(axis=1)
    weekend = np.array([d.weekday() >= 5 for d in days])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(temp[~weekend], load[~weekend], s=10, color=BLUE, alpha=0.55, linewidths=0, label="Mon–Fri")
    ax.scatter(temp[weekend], load[weekend], s=10, color=ORANGE, alpha=0.7, linewidths=0, label="Sat–Sun")
    ax.axvline(T_BASE, color=TEXT2, linewidth=0.8, linestyle="--")
    ax.text(T_BASE + 0.3, ax.get_ylim()[1] * 0.98, f"T_base = {T_BASE:.0f} °C", color=TEXT2, fontsize=9, va="top")
    ax.set_xlabel("daily mean temperature, population-weighted DE (°C)", color=TEXT2)
    ax.set_ylabel("daily mean load (GW)", color=TEXT2)
    ax.set_title("Load vs temperature, last 3 years (one dot = one day)", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    style(ax, kfmt=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def ladder(Y: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    labels = {"A": "A  T only", "B": "B  + time of day", "C": "C  + weekday", "D": "D  heating degrees"}
    days = default_test_days(Y, 28)
    rows = []
    for v in "ABCD":
        f = make_forecast(v)
        res = walk_forward(f, Y, days)
        e = res.forecast - res.actual
        rows.append({"variant": labels[v], "rmse": rmse(e), "bias": e.mean(),
                     "beta (MW per °C)": f.last_w[-1]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "ladder.csv", index=False)
    print("\nLadder (same 28 test days):")
    print(df.round(1).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(4), df.rmse, color=BLUE, width=0.6)
    for i, v in enumerate(df.rmse):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", color=TEXT, fontsize=10)
    ax.axhline(3233, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(3.4, 3233, "seasonal naive 3,233", ha="right", va="bottom", color=TEXT2, fontsize=9)
    ax.set_xticks(range(4))
    ax.set_xticklabels(df.variant, fontsize=9)
    ax.set_title("RMSE (MW) as ingredients are added, no past load used", loc="left", color=TEXT, fontsize=11)
    style(ax, kfmt=False)
    fig.tight_layout()
    fig.savefig(out / "ladder.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).parent
    run(make_forecast("D"), NAME, out)
    Y = to_daily_matrix(load_series(refresh=False))
    scatter_plot(Y, out / "scatter_load_vs_temperature.png")
    ladder(Y, out)
