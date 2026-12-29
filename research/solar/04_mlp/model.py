"""
Solar 04 — simple MLP, one sample per day (as load model 05):

    x_D = [hourly GHI, DHI, cloud, clear-sky (4×24), regional daily GHI (4), mean T, snow3, season, Sat/Sun/holiday] ∈ ℝ¹⁰⁶
    cf_D = Y_D / cap(D) ∈ ℝ⁹⁶  ≈  MLP(x_D)       128 ReLU, mean of 3 seeds, weight decay α (chosen on val)

Sees the whole day at once (so it can learn shapes, e.g. morning fog vs afternoon clouds), but has only ~600
training days. Night forced to 0. Refit weekly on days ≤ D−2.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

HERE = Path(__file__).parent


def make(F, alpha):
    X = C.day_features(F); cf = F["Y"].values / F["cap"].values[:, None]; day = ~C.night(F); days = F["days"]

    def fit(D):
        m = C.train_mask(F, D); return C.mlp_fit(X[m], cf[m], alpha)

    def factory():
        ref = C.Refit(fit)
        def f(D):
            i = days.get_loc(D); return np.where(day[i], ref(D)(X[i]) * F["cap"].iloc[i], 0.0)
        return f
    return factory


if __name__ == "__main__":
    t0 = time.time(); F = C.build(); grid = {}
    for a in [1.0, 10.0, 100.0]:
        grid[a] = C.val_score(make(F, a), F)["val_long"]; print(f"alpha={a}: val_long {grid[a]:.0f}", flush=True)
    a = min(grid, key=grid.get); sel = time.time() - t0
    C.final(f"04 MLP daily (α={a:g}, 3 seeds)", make(F, a), F, HERE,
            extra={"chosen": f"alpha={a:g}", "grid": grid, "select_s": round(sel, 1)})
