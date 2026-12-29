"""
03 — gradient-boosted trees (sklearn HistGradientBoosting, = LightGBM's algorithm), pointwise rows.
All per-slot features (power curves, speeds, shear, gusts, storm share, direction u/v, T, GHI, hour, season,
calendar). Target cf = Y/cap (trees cannot extrapolate a growing level). Trees learn the fleet power curve,
storm cut-out and curtailment patterns without hand-made products. Refit weekly. Config on validation.
"""
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import common as C

CONFIGS = {"small (300 it, lr .05)": dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40),
           "large (1000 it, lr .03)": dict(max_iter=1000, learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=40)}


def make(F, cfg):
    X3, _ = C.slot_features(F); cf = F["Y"].values / F["cap"].values[:, None]; days = F["days"]

    def fit(D):
        m = C.train_mask(F, D)
        return HistGradientBoostingRegressor(l2_regularization=1.0, random_state=0, **CONFIGS[cfg]).fit(
            X3[m].reshape(-1, X3.shape[-1]), cf[m].reshape(-1))

    def factory():
        ref = C.Refit(fit)
        return lambda D: ref(D).predict(X3[days.get_loc(D)]) * F["cap"].iloc[days.get_loc(D)]
    return factory


def main(kind, out):
    t0 = time.time(); F = C.build(kind); grid = {}
    for c in CONFIGS:
        grid[c] = C.val_score(make(F, c), F)["val_long"]; print(f"{c}: val_long {grid[c]:.0f}", flush=True)
    c = min(grid, key=grid.get)
    C.final(f"03 GBDT pointwise, {c}", make(F, c), F, out, extra={"chosen": c, "grid": grid, "select_s": round(time.time() - t0, 1)})
