"""
Model 06 — gradient-boosted trees (histogram GBDT; sklearn HistGradientBoostingRegressor,
same algorithm family as LightGBM/XGBoost; LightGBM itself needs libomp, which macOS lacks).

POINTWISE framing: one row per (day d, slot k) instead of one 96-vector per day.

    row features : slot k, weekday, sin/cos day-of-year, holiday shares (D−1, D, D+1), school share,
                   Dec-24/31 flags, HDD[d,k], HDD[d−7,k], daily-mean HDD (d and d−1), dark[d,k],
                   load lags at the same slot  Y[d−2,k], Y[d−7,k], Y[d−14,k]  and the daily means of d−2, d−7
    target       : Y[d,k] − Y[d−7,k]            (change vs last week: trees cannot extrapolate a drifting level)
    forecast     : Y[D−7,k] + tree(x_{D,k})

A tree ensemble is a sum of piecewise-constant functions: it learns rules like
"holiday & HDD > 8 → −X MW" without any parametric form, but it cannot extrapolate beyond the target range seen.
Trained on all days ≥ `start` and ≤ D−2, refit every 7 days. Deterministic (no subsampling).
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared import protocol                      # noqa: E402
from shared.backtest import run                  # noqa: E402

HERE = Path(__file__).parent
REFIT_EVERY = 7


def row_features(F: dict) -> tuple[np.ndarray, list[str]]:
    """X[day, slot, feature] for every day and slot."""
    days = F["days"]; n = len(days); Y = F["Y"].values; cal = F["calendar"]
    H = F["weather"].values; DK = F["daylight"].values
    sh = lambda a, k: np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])        # a[d−k]
    hm = np.nanmean(H, axis=1); ym = np.nanmean(Y, axis=1)
    shv = lambda v, k: np.r_[np.full(k, np.nan), v[:-k]]
    wd = cal[["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]].values.argmax(1)
    per_day = {"weekday": wd, "sin_doy": cal.sin_doy.values, "cos_doy": cal.cos_doy.values,
               "pub_D": cal.pub_D.values, "pub_prev": cal.pub_prev.values, "pub_next": cal.pub_next.values,
               "school": cal.school.values, "dec24": cal.dec24.values, "dec31": cal.dec31.values,
               "hdd_mean": hm, "hdd_mean_prev": shv(hm, 1), "ym_lag2": shv(ym, 2), "ym_lag7": shv(ym, 7)}
    per_slot = {"hdd": H, "hdd_lag7": sh(H, 7), "dark": DK, "y_lag2": sh(Y, 2), "y_lag7": sh(Y, 7), "y_lag14": sh(Y, 14)}
    names = ["slot"] + list(per_day) + list(per_slot)
    cols = [np.broadcast_to(np.arange(96), (n, 96))]
    cols += [np.broadcast_to(np.asarray(v, float)[:, None], (n, 96)) for v in per_day.values()]
    cols += [np.asarray(v, float) for v in per_slot.values()]
    return np.stack(cols, axis=2), names


def make(F: dict, start: str, max_iter: int, leaves: int, lr: float = 0.08, min_leaf: int = 100):
    days = F["days"]; Y = F["Y"].values
    X, names = row_features(F)
    base = np.vstack([np.full((7, 96), np.nan), Y[:-7]])        # Y[d−7]
    T = Y - base
    cat = [names.index("weekday")]
    state = {}

    def fit(last_train):
        m = (days >= pd.Timestamp(start)) & (days <= last_train)
        Xt = X[m].reshape(-1, X.shape[2]); Tt = T[m].reshape(-1)
        ok = np.isfinite(Tt)
        return HistGradientBoostingRegressor(
            max_iter=max_iter, max_leaf_nodes=leaves, learning_rate=lr, min_samples_leaf=min_leaf,
            l2_regularization=1.0, categorical_features=cat, random_state=0).fit(Xt[ok], Tt[ok])

    def forecast(history, D):
        Dt = pd.Timestamp(D)
        if "fit_D" not in state or (Dt - state["fit_D"]).days >= REFIT_EVERY:
            state["model"], state["fit_D"] = fit(Dt - pd.Timedelta(days=2)), Dt
        i = days.get_loc(Dt)
        return base[i] + state["model"].predict(X[i])
    return forecast


if __name__ == "__main__":
    import itertools
    F, Yd = protocol.load_features(); rows = []
    GRID = HERE / "grid_validation.csv"
    for start, it, lv in ([] if GRID.exists() else itertools.product(["2020-01-08", "2022-01-01"], [100, 300, 600], [15, 31, 63])):
        v, per = protocol.val_long(lambda: make(F, start, it, lv), Yd)
        rows.append({"start": start, "max_iter": it, "leaves": lv, "val_long": v, **per}); print(rows[-1], flush=True)
    G = pd.read_csv(GRID) if GRID.exists() else pd.DataFrame(rows).sort_values("val_long")
    G.to_csv(GRID, index=False)
    b = G.iloc[0]; print("\nbest on validation:", b.to_dict())
    run(make(F, b.start, int(b.max_iter), int(b.leaves)), f"06 GBDT ({b.start[:4]}+, {int(b.max_iter)} it, {int(b.leaves)} leaves)",
        HERE, Y=Yd, test_days=protocol.TEST)
    pd.Series({"start": b.start, "max_iter": b.max_iter, "leaves": b.leaves, "val_long": b.val_long}).to_csv(HERE / "chosen.csv")
