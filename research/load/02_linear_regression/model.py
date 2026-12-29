"""
Model 02 — linear regression on lagged days ("learned mixture of shift operators").

    ŷ[D, k] = w₀ + Σ_{d ∈ L} w_d · Y[D−d, k],       L = {2,3,4,5,6,7,14,21,28}

Same weights for every slot k and every weekday (that's the simplification).

Training set, rebuilt for each target day D from the information set only:
    one row per (training day t, slot k), t in the last TRAIN_DAYS days of history
    A[(t,k), :] = [1, Y[t−2,k], Y[t−3,k], …, Y[t−28,k]]      (M × p,  M ≈ 365·96, p = 10)
    b[(t,k)]    =  Y[t, k]

Ordinary least squares:   w* = argmin_w ‖A w − b‖₂²   (solved with numpy lstsq, i.e. via SVD;
equivalent to the normal equations AᵀA w = Aᵀb, just numerically safer).
"""

from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.backtest import run  # noqa: E402
from shared.plotting import BLUE, TEXT, TEXT2, style  # noqa: E402

NAME = "02 linear regression (lags 2–7,14,21,28)"
LAGS = [2, 3, 4, 5, 6, 7, 14, 21, 28]
TRAIN_DAYS = 365

fitted_weights: list[pd.Series] = []  # one weight vector per backtest day (for inspection)


def design_matrix(Y: pd.DataFrame, days) -> np.ndarray:
    """Stack [1, Y[t−d, k] for d in LAGS] for all t in days, k in 0..95  →  (len(days)·96, 1+|L|)."""
    cols = [np.ones(len(days) * 96)]
    for d in LAGS:
        cols.append(np.concatenate([Y.loc[t - timedelta(days=d)].to_numpy() for t in days]))
    return np.column_stack(cols)


def fit(history: pd.DataFrame) -> np.ndarray:
    first_ok = history.index[0] + timedelta(days=max(LAGS))
    candidates = [t for t in history.index[-TRAIN_DAYS:] if t >= first_ok]
    # keep only training days where target and all lags are complete (drops DST/missing days)
    days = [t for t in candidates
            if not history.loc[t].isna().any()
            and all(not history.loc[t - timedelta(days=d)].isna().any() for d in LAGS)]
    A = design_matrix(history, days)
    b = np.concatenate([history.loc[t].to_numpy() for t in days])
    w, *_ = np.linalg.lstsq(A, b, rcond=None)
    return w


def forecast(history: pd.DataFrame, target_day: date) -> np.ndarray:
    w = fit(history)
    fitted_weights.append(pd.Series(w, index=["w0"] + [f"D-{d}" for d in LAGS], name=target_day))
    return design_matrix(history, [target_day]) @ w


def plot_weights(path: Path) -> None:
    import matplotlib.pyplot as plt

    W = pd.DataFrame(fitted_weights)
    w = W.drop(columns="w0").iloc[-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(range(len(w)), w.values, color=BLUE, width=0.65)
    for i, v in enumerate(w.values):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9, color=TEXT)
    ax.axhline(0, color=TEXT2, linewidth=0.8)
    ax.set_xticks(range(len(w)))
    ax.set_xticklabels(w.index)
    ax.set_title(f"Learned weights w_d (fit for {W.index[-1]}), "
                 f"Σw_d = {w.sum():.3f}, w₀ = {W.w0.iloc[-1]:,.0f} MW", loc="left", color=TEXT, fontsize=11)
    style(ax, kfmt=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    W.to_csv(path.with_suffix(".csv"))


if __name__ == "__main__":
    out = Path(__file__).parent
    run(forecast, NAME, out)
    plot_weights(out / "weights.png")
    print("\nlast fitted weights:\n", fitted_weights[-1].round(3).to_string())
