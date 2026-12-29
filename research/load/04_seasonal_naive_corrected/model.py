"""
Model 04 — seasonal naive + physical corrections (temperature, daylight).

    ŷ[D,k] = Y[D−7,k] + β·ΔHDD[D,k] + δ·Δdark[D,k]

    ΔHDD[D,k]  = HDD[D,k] − HDD[D−7,k],   HDD = max(0, 15 °C − T)   "how much colder than last week"
    Δdark[D,k] = dark[D,k] − dark[D−7,k],  dark ∈ {0,1} sun below horizon   "darker than last week"

Equivalently we regress the week-over-week change  z[t,k] = Y[t,k] − Y[t−7,k]
on (ΔHDD, Δdark), without intercept, by OLS over the last TRAIN_DAYS days:

    z ≈ β·ΔHDD + δ·Δdark        (2 parameters; the level comes for free from Y[D−7])

Variants:  a = temperature only (β),   b = temperature + daylight (β, δ)  ← headline
Caveat as in 03: T on day D is near-observed ("oracle" weather forecast).
"""

from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.backtest import default_test_days, rmse, run, walk_forward  # noqa: E402
from shared.daylight import dark_matrix  # noqa: E402
from shared.data import load_series, to_daily_matrix  # noqa: E402
from shared.plotting import BLUE, ORANGE, TEXT, TEXT2, style  # noqa: E402
from shared.weather import load_temperature, to_daily_matrix_temp  # noqa: E402

NAME = "04 seasonal naive + ΔHDD + Δdark"
TRAIN_DAYS = 365
T_BASE = 15.0

T = to_daily_matrix_temp(load_temperature())
HDD = np.maximum(0.0, T_BASE - T)
DARK = dark_matrix(T.index)


def deltas(days, use_dark: bool) -> np.ndarray:
    cols = [np.concatenate([(HDD.loc[t] - HDD.loc[t - timedelta(days=7)]).to_numpy() for t in days])]
    if use_dark:
        cols.append(np.concatenate([(DARK.loc[t] - DARK.loc[t - timedelta(days=7)]).to_numpy() for t in days]))
    return np.column_stack(cols)


def make_forecast(use_dark: bool):
    def forecast(history: pd.DataFrame, target_day: date) -> np.ndarray:
        def ok(t):
            return (t - timedelta(days=7) in history.index
                    and not history.loc[t].isna().any()
                    and not history.loc[t - timedelta(days=7)].isna().any()
                    and not HDD.loc[t].isna().any() and not HDD.loc[t - timedelta(days=7)].isna().any())
        days = [t for t in history.index[-TRAIN_DAYS:] if ok(t)]
        A = deltas(days, use_dark)
        z = np.concatenate([(history.loc[t] - history.loc[t - timedelta(days=7)]).to_numpy() for t in days])
        w, *_ = np.linalg.lstsq(A, z, rcond=None)
        forecast.last_w = w
        base = history.loc[target_day - timedelta(days=7)].to_numpy()
        return base + deltas([target_day], use_dark) @ w
    return forecast


def physics_plot(Y: pd.DataFrame, out: Path) -> None:
    """Week-over-week change of daily mean load vs change in daily mean HDD."""
    import matplotlib.pyplot as plt

    days = [t for t in Y.index[-365:] if t - timedelta(days=7) in Y.index
            and not Y.loc[[t, t - timedelta(days=7)]].isna().any().any()
            and not HDD.loc[[t, t - timedelta(days=7)]].isna().any().any()]
    dz = np.array([(Y.loc[t] - Y.loc[t - timedelta(days=7)]).mean() for t in days]) / 1000
    dh = np.array([(HDD.loc[t] - HDD.loc[t - timedelta(days=7)]).mean() for t in days])
    beta = np.linalg.lstsq(dh[:, None], dz, rcond=None)[0][0]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(dh, dz, s=12, color=BLUE, alpha=0.6, linewidths=0)
    xs = np.linspace(dh.min(), dh.max(), 2)
    ax.plot(xs, beta * xs, color=ORANGE, linewidth=2)
    ax.text(xs[1], beta * xs[1], f"  slope β ≈ {beta * 1000:,.0f} MW / K", color=TEXT, fontsize=10, va="center")
    ax.axhline(0, color=TEXT2, linewidth=0.6)
    ax.axvline(0, color=TEXT2, linewidth=0.6)
    ax.set_xlabel("ΔHDD vs same weekday last week (K, daily mean)", color=TEXT2)
    ax.set_ylabel("Δload vs same weekday last week (GW, daily mean)", color=TEXT2)
    ax.set_title("Week-over-week: colder than last week → more load (last 365 days)",
                 loc="left", color=TEXT, fontsize=11)
    style(ax, kfmt=False)
    fig.tight_layout()
    fig.savefig(out / "physics_dload_vs_dhdd.png", dpi=120)
    plt.close(fig)


def ladder(Y: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    days = default_test_days(Y, 28)
    rows = []
    res = walk_forward(lambda h, d: h.loc[d - timedelta(days=7)].to_numpy(), Y, days)
    rows.append({"variant": "01 seasonal naive", "rmse": rmse(res.forecast - res.actual),
                 "bias": (res.forecast - res.actual).mean(), "beta MW/K": 0.0, "delta MW": 0.0})
    for label, use_dark in [("04a + ΔHDD", False), ("04b + ΔHDD + Δdark", True)]:
        f = make_forecast(use_dark)
        res = walk_forward(f, Y, days)
        e = res.forecast - res.actual
        rows.append({"variant": label, "rmse": rmse(e), "bias": e.mean(),
                     "beta MW/K": f.last_w[0], "delta MW": f.last_w[1] if use_dark else 0.0})
    df = pd.DataFrame(rows)
    df.to_csv(out / "ladder.csv", index=False)
    print("\nLadder (same 28 test days):")
    print(df.round(1).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(range(len(df)), df.rmse, color=BLUE, width=0.55)
    for i, v in enumerate(df.rmse):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", color=TEXT, fontsize=10)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df.variant, fontsize=9)
    ax.set_title("RMSE (MW): last week + physical corrections", loc="left", color=TEXT, fontsize=11)
    style(ax, kfmt=False)
    fig.tight_layout()
    fig.savefig(out / "ladder.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).parent
    run(make_forecast(True), NAME, out)
    Y = to_daily_matrix(load_series(refresh=False))
    ladder(Y, out)
    physics_plot(Y, out)
