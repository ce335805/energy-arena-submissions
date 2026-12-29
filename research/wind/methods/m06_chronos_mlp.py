"""
06 — Chronos base (05) + MLP residual correction (= load winner load/16, adapted):
    ŷ_D = B_D + cap(D)·f_θ(x_D),   f_θ ≈ (Y_d − B_d)/cap(d) on days d ≤ D−2,   x_D = [04's daily vector, hourly base cf]
Training residuals come from base forecasts made exactly as at forecast time (walk-forward table of 05).
"""
import importlib.util, time
from pathlib import Path
import numpy as np
import common as C

_s = importlib.util.spec_from_file_location("wind05", Path(__file__).parent / "m05_chronos.py")
m05 = importlib.util.module_from_spec(_s); _s.loader.exec_module(m05)


def make(F, B, alpha):
    cap = F["cap"].values[:, None]; Bcf = B / cap
    X = np.nan_to_num(np.hstack([C.day_features(F), C.hourly(np.nan_to_num(Bcf))]))
    R = F["Y"].values / cap - Bcf; has_b = np.isfinite(Bcf).all(1); days = F["days"]

    def fit(D):
        m = C.train_mask(F, D, has_b); return C.mlp_fit(X[m], R[m], alpha)

    def factory():
        ref = C.Refit(fit)
        return lambda D: B[days.get_loc(D)] + ref(D)(X[days.get_loc(D)]) * cap[days.get_loc(D), 0]
    return factory


def main(kind, out):
    t0 = time.time(); F = C.build(kind); T, _ = m05.base_table(F); B = m05.base_matrix(F, T); grid = {}
    for a in [1.0, 10.0, 100.0]:
        grid[a] = C.val_score(make(F, B, a), F)["val_long"]; print(f"alpha={a:g}: val_long {grid[a]:.0f}", flush=True)
    a = min(grid, key=grid.get)
    C.final(f"06 Chronos base + MLP residual correction (α={a:g})", make(F, B, a), F, out,
            extra={"chosen": f"alpha={a:g}", "grid": grid, "select_s": round(time.time() - t0, 1)})
