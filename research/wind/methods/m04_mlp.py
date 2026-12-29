"""
04 — simple MLP, one sample per day:  x_D (hourly pc12, wind speed, storm, shear, regional pc12, daily u/v/T/GHI,
season, calendar) → cf_D ∈ ℝ⁹⁶.  128 ReLU, mean of 3 seeds, weight decay α on validation. Refit weekly.
"""
import time
import numpy as np
import common as C


def make(F, alpha):
    X = np.nan_to_num(C.day_features(F)); cf = F["Y"].values / F["cap"].values[:, None]; days = F["days"]

    def fit(D):
        m = C.train_mask(F, D); return C.mlp_fit(X[m], cf[m], alpha)

    def factory():
        ref = C.Refit(fit)
        return lambda D: ref(D)(X[days.get_loc(D)]) * F["cap"].iloc[days.get_loc(D)]
    return factory


def main(kind, out):
    t0 = time.time(); F = C.build(kind); grid = {}
    for a in [1.0, 10.0, 100.0]:
        grid[a] = C.val_score(make(F, a), F)["val_long"]; print(f"alpha={a:g}: val_long {grid[a]:.0f}", flush=True)
    a = min(grid, key=grid.get)
    C.final(f"04 MLP daily (α={a:g}, 3 seeds)", make(F, a), F, out,
            extra={"chosen": f"alpha={a:g}", "grid": grid, "select_s": round(time.time() - t0, 1)})
