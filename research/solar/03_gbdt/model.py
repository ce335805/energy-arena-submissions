"""
Solar 03 — gradient-boosted trees (histogram GBDT = LightGBM's algorithm; sklearn HistGradientBoostingRegressor).

Pointwise: one row per daytime quarter-hour, 20 features (GHI, DHI, beam, clear-sky, clear-sky index, cloud, T,
regional GHI S/W/N/E, solar elevation, hour sin/cos, season sin/cos, snow3, Sat, Sun, holiday). Target = capacity factor
cf = Y / cap(D), because trees cannot extrapolate a growing level (capacity +15–20 %/yr).
Trees learn the non-linear conversion (saturation, low-sun angles, snow) without hand-made products.
Refit weekly on days ≤ D−2. Config chosen on validation.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import common as C

HERE = Path(__file__).parent
CONFIGS = {"small (300 it, lr .05)": dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40),
           "large (1000 it, lr .03)": dict(max_iter=1000, learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=40)}


def make(F, cfg):
    X3, _ = C.slot_features(F); cf = F["Y"].values / F["cap"].values[:, None]; day = ~C.night(F); days = F["days"]

    def fit(D):
        m = C.train_mask(F, D)
        return HistGradientBoostingRegressor(l2_regularization=1.0, random_state=0, **CONFIGS[cfg]).fit(
            X3[m][day[m]], cf[m][day[m]])

    def factory():
        ref = C.Refit(fit)
        def f(D):
            i = days.get_loc(D)
            return np.where(day[i], ref(D).predict(X3[i]) * F["cap"].iloc[i], 0.0)
        return f
    return factory


if __name__ == "__main__":
    t0 = time.time(); F = C.build(); grid = {}
    for c in CONFIGS:
        grid[c] = C.val_score(make(F, c), F)["val_long"]; print(f"{c}: val_long {grid[c]:.0f}", flush=True)
    c = min(grid, key=grid.get); sel = time.time() - t0
    C.final(f"03 GBDT pointwise, {c}", make(F, c), F, HERE, extra={"chosen": c, "grid": grid, "select_s": round(sel, 1)})
