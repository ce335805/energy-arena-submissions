"""
01 — naive benchmarks (no fitting), choice on validation:
    d1      ŷ(D,k) = p(D−1,k)
    d7      ŷ(D,k) = p(D−7,k)
    mix     ŷ = ½ [p(D−1,k) + p(D−7,k)]
    classic ŷ = p(D−7,k) on Mon/Sat/Sun, p(D−1,k) on Tue–Fri  (standard EPF naive, Conejo et al. 2005)
"""
import numpy as np, pandas as pd
import common as C


def make(F, kind):
    P = F["Y"].values; days = F["days"]
    def f(D):
        i = days.get_loc(D); a, b = P[i - 1], P[i - 7]
        if kind == "d1": return a
        if kind == "d7": return b
        if kind == "mix": return .5 * (a + b)
        return b if D.dayofweek in (0, 5, 6) else a
    return lambda: f


def main(out):
    F = C.build(); grid = {}
    for k in ["d1", "d7", "mix", "classic"]:
        grid[k] = C.val_score(make(F, k), F, n_jobs=1)["val_long"]; print(f"{k}: val_long {grid[k]:.2f}", flush=True)
    k = min(grid, key=grid.get)
    C.final(f"01 naive ({k})", make(F, k), F, out, n_jobs=1, extra={"chosen": k, "grid": grid})
