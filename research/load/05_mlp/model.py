"""
Model 05 — "brute force" MLP: throw features at a small neural network.

    ŷ[D] = f_θ(x_D) ∈ ℝ⁹⁶,   x_D = concat of feature groups (shared/features.py)

    f_θ: ℝᵐ → ℝ¹²⁸ → ℝ⁹⁶   (one hidden ReLU layer, L2 weight decay α, Adam)

Questions this folder answers (see results.csv / grid.png):
  1. Which information helps?      groups: calendar → +weather,daylight → +lags
  2. Is more history better?       training start 2020 / 2022 / 2023 / last 365 days
  3. Predict level or change?      target Y[D]  vs  Y[D] − Y[D−7]   ("delta")

Honest protocol: hyperparameters/variants are compared on a VALIDATION block
(28 days before the test window); the TEST window (same 28 days as models 01–04)
is only looked at to report. The net is refit every 7 days (3 seeds averaged);
every fit sees only days ≤ D−2 of its refit date.
"""
from __future__ import annotations
import sys, warnings
from datetime import date, timedelta
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.neural_network import MLPRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared import features                                  # noqa: E402
from shared.backtest import rmse, run, walk_forward          # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
TEST = [date(2026, 11, 13) + timedelta(days=i) for i in range(28)]      # == models 01–04
VAL = [date(2026, 10, 16) + timedelta(days=i) for i in range(28)]       # 28 days before test
HIDDEN, ALPHA, SEEDS, REFIT_EVERY = (128,), 1e-2, 3, 7
SEED_OFFSET = 0          # run r of the seed study uses random_state = SEED_OFFSET + s


def make_forecaster(F: dict, groups: list[str], start: str, delta: bool, F_pred: dict | None = None):
    """Train on features F; the features used for the *forecast row* come from F_pred (default: F).
    Lets us train on actual weather but predict from weather forecasts, or train on forecasts too."""
    stack = lambda G: np.hstack([G[g].values for g in groups])
    X = stack(F)
    Xp = X if F_pred is None else stack(F_pred)
    Y = F["Y"].values; days = F["days"]
    base = F["Y"].shift(7).values                      # Y[D−7]
    T = (Y - base) if delta else Y
    state = {}

    def fit(last_train: pd.Timestamp):
        start_ts = pd.Timestamp(start) if isinstance(start, str) else last_train - pd.Timedelta(days=start)
        m = (days >= start_ts) & (days <= last_train)
        m &= np.isfinite(X).all(1) & np.isfinite(T).all(1)
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-6
        tm, ts = T[m].mean(0), T[m].std(0) + 1e-6
        nets = [MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", alpha=ALPHA, max_iter=300, random_state=SEED_OFFSET + s,
                             learning_rate_init=1e-3).fit((X[m] - mu) / sd, (T[m] - tm) / ts)
                for s in range(SEEDS)]
        return nets, mu, sd, tm, ts

    def forecast(history: pd.DataFrame, D: date) -> np.ndarray:
        Dt = pd.Timestamp(D)
        if "fit_D" not in state or (Dt - state["fit_D"]).days >= REFIT_EVERY:
            state["model"], state["fit_D"] = fit(Dt - pd.Timedelta(days=2)), Dt
        nets, mu, sd, tm, ts = state["model"]
        i = days.get_loc(Dt)
        z = (Xp[i] - mu) / sd
        out = np.mean([n.predict(z[None])[0] for n in nets], axis=0) * ts + tm
        return out + base[i] if delta else out
    return forecast


def evaluate(F, Yd, groups, start, delta, days, F_pred=None):
    res = walk_forward(make_forecaster(F, groups, start, delta, F_pred), Yd, days)
    e = res.forecast - res.actual
    return rmse(e), float(e.mean())


VARIANTS = {   # name: (groups, delta)
    "05a calendar":                 (["calendar"], False),
    "05b +weather+daylight":        (["calendar", "weather", "daylight"], False),
    "05c +lags (level)":            (["calendar", "weather", "daylight", "lags"], False),
    "05d +lags (Δ to D−7)":         (["calendar", "weather", "daylight", "lags"], True),
}
STARTS = {"2020+": "2020-01-08", "2022+": "2022-01-01", "2023+": "2023-01-01", "last 365d": "2025-11-01"}

if __name__ == "__main__":
    F = features.build(); Yd = F["Y"].copy(); Yd.index = Yd.index.date
    rows = []
    for vn, (g, dl) in VARIANTS.items():
        for sn, st in STARTS.items():
            v, vb = evaluate(F, Yd, g, st, dl, VAL)
            t, tb = evaluate(F, Yd, g, st, dl, TEST)
            rows.append({"variant": vn, "start": sn, "val_rmse": v, "val_bias": vb, "test_rmse": t, "test_bias": tb})
            print(f"{vn:24s} {sn:10s} val {v:7,.0f} ({vb:+6,.0f})   test {t:7,.0f} ({tb:+6,.0f})", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "results.csv", index=False)
