"""
03 — gradient-boosted trees (sklearn HistGradientBoosting = LightGBM's algorithm; lightgbm itself lacks libomp here).
Pooled over quarter-hours (one row per (D,k), slot as a feature), same features as LEAR + slot sin/cos.
Trees learn the bent merit-order curve (price vs residual load) and interactions without hand-made terms, but
cannot extrapolate beyond the price range seen in training. Refit every 7 days on days ≤ D−1.
'03_gbdt_plus' = with the extended covariates.
"""
import itertools
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import common as C

CONFIGS = {"small": dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50),
           "large": dict(max_iter=1200, learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=50)}


def make(F, X, ok, cfg, window):
    Y = F["Y"].values; days = F["days"]

    def fit(D):
        m = C.train_mask(F, D, ok, window)
        return HistGradientBoostingRegressor(l2_regularization=1.0, random_state=0, **CONFIGS[cfg]).fit(
            X[m].reshape(-1, X.shape[-1]), Y[m].reshape(-1))

    def factory():
        ref = C.Refit(fit, every=7)
        return lambda D: ref(D).predict(X[days.get_loc(D)])
    return factory


def main(out):
    ext = out.name.endswith("_plus"); F = C.build(ext); X, names = C.design(F, ext); ok = C.design_ok(X)
    k = np.arange(96) / 96 * 2 * np.pi; n = len(X)
    X = np.concatenate([X, np.broadcast_to(np.sin(k), (n, 96))[..., None], np.broadcast_to(np.cos(k), (n, 96))[..., None]], -1)
    grid = {}
    for c, w in itertools.product(CONFIGS, [364, None]):
        key = f"{c} window={w or 'all'}"
        grid[key] = C.val_score(make(F, X, ok, c, w), F)["val_long"]; print(f"{key}: val_long {grid[key]:.2f}", flush=True)
    key = min(grid, key=grid.get); c, w = key.split(); w = w.split("=")[1]; w = None if w == "all" else int(w)
    C.final(f"03 GBDT{' +ext' if ext else ''} ({key})", make(F, X, ok, c, w), F, out,
            extra={"chosen": key, "grid": grid, "features": len(names) + 2})
