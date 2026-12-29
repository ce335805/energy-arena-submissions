"""
05 — Chronos base (04) + neural-network residual correction (the solar 06 / wind 06 / load 16 recipe):

    ŷ_D = B_D + f_θ(x_D),      f_θ ≈ Y_d − B_d  fitted on days d ≤ D−1 (MLP 128 hidden, 3 seeds, α on validation)

B_d = 04's chosen Chronos forecast made walk-forward (context ending d−1), so the training residuals are exactly
the errors Chronos makes at forecast time. x_D (daily vector, hourly resolution):
    base B_D (24), prices of D−1 (24), load / solar / wind / residual-load forecasts (4 × 24),
    outages DE + FR (2 × 24), gas, CO₂, neighbour prices of D−1 (9 daily means), weekday + holiday (8)
f_θ outputs all 96 quarter-hours → it can also learn the intra-hour shape the hourly Chronos + spline misses.
"""
import importlib.util, time
from pathlib import Path
import numpy as np
import common as C

_s = importlib.util.spec_from_file_location("m04", Path(__file__).parent / "m04_chronos.py")
m04 = importlib.util.module_from_spec(_s); _s.loader.exec_module(m04)


def day_vector(F, B):
    H = C.hourly; P1 = C.shift(F["Y"].values, 1)
    parts = [H(np.nan_to_num(B)), H(P1)] + [H(F[k].values) / 1e3 for k in ["load", "solar", "wind", "rl", "out_de", "out_fr"]]
    parts += [F["gas_ttf"].values[:, None], F["co2"].values[:, None],
              np.stack([C.shift(F[f"nb_{z}"].values, 1).mean(1) for z in C.NB], 1), F["cal"].values]
    return np.hstack(parts)


def make(F, B, X, ok, alpha):
    R = F["Y"].values - B; days = F["days"]

    def fit(D):
        m = C.train_mask(F, D, ok); return C.mlp_fit(X[m], R[m], alpha)

    def factory():
        ref = C.Refit(fit, every=7)
        return lambda D: B[days.get_loc(D)] + ref(D)(X[days.get_loc(D)])
    return factory


def main(out):
    t0 = time.time(); F = C.build(ext=True); cfg = m04.chosen()
    T = m04.table(F, cfg["model"], cfg["res"], cfg["ctx"], cfg["covset"], list(range(60, len(F["days"]))))
    B = m04.base_matrix(F, T, cfg["res"]); X = day_vector(F, B)
    ok = np.isfinite(B).all(1) & np.isfinite(X).all(1); X = np.nan_to_num(X)
    print(f"training days with base + features: {ok.sum()}", flush=True); grid = {}
    for a in [1.0, 10.0, 100.0]:
        grid[a] = C.val_score(make(F, B, X, ok, a), F)["val_long"]; print(f"alpha={a:g}: val_long {grid[a]:.2f}", flush=True)
    a = min(grid, key=grid.get)
    C.final(f"05 Chronos ({cfg['res']}, {cfg['ctx']} d, cov={cfg['covset']}) + MLP residual (α={a:g})", make(F, B, X, ok, a), F, out,
            extra={"chosen": f"alpha={a:g}", "grid": grid, "base": cfg, "select_s": round(time.time() - t0, 1)})
