"""
Solar 06 — Chronos base (05) + MLP residual correction = the load winner (load/16) adapted to solar.

    ŷ_D = B_D + cap(D) · f_θ(x_D),     f_θ ≈ (Y_d − B_d)/cap(d)  learned on days d ≤ D−2
    x_D = [04's daily weather vector (103), hourly base cf (24)]      128 ReLU, mean of 3 seeds, α on val

Training residuals come from base forecasts made exactly as at forecast time (walk-forward table from 05).
"""
import importlib.util, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

HERE = Path(__file__).parent
_s = importlib.util.spec_from_file_location("solar05", HERE.parent / "05_chronos" / "model.py")
m05 = importlib.util.module_from_spec(_s); _s.loader.exec_module(m05)


def make(F, B, alpha):
    cap = F["cap"].values[:, None]; Bcf = B / cap
    X = np.hstack([C.day_features(F), C.hourly(np.nan_to_num(Bcf))])
    R = F["Y"].values / cap - Bcf; has_b = np.isfinite(Bcf).all(1); day = ~C.night(F); days = F["days"]

    def fit(D):
        m = C.train_mask(F, D, has_b); return C.mlp_fit(X[m], R[m], alpha)

    def factory():
        ref = C.Refit(fit)
        def f(D):
            i = days.get_loc(D); return np.where(day[i], B[i] + ref(D)(X[i]) * cap[i, 0], 0.0)
        return f
    return factory


if __name__ == "__main__":
    t0 = time.time(); F = C.build(); T, _ = m05.base_table(F); B = m05.base_matrix(F, T); grid = {}
    for a in [1.0, 10.0, 100.0]:
        grid[a] = C.val_score(make(F, B, a), F)["val_long"]; print(f"alpha={a}: val_long {grid[a]:.0f}", flush=True)
    a = min(grid, key=grid.get); sel = time.time() - t0
    C.final(f"06 Chronos base + MLP residual correction (α={a:g})", make(F, B, a), F, HERE,
            extra={"chosen": f"alpha={a:g}", "grid": grid, "select_s": round(sel, 1)})
