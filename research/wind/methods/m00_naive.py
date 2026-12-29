"""00 — naive persistence ŷ_D = Y_{D−2} (latest complete day at the deadline). No weather. The floor."""
import numpy as np, pandas as pd
import common as C


def make(F):
    Y = F["Y"]
    def factory():
        def f(D):
            for lag in range(2, 9):
                y = Y.loc[D - pd.Timedelta(days=lag)].values
                if np.isfinite(y).all(): return y
        return f
    return factory


def main(kind, out):
    F = C.build(kind); C.final("00 naive persistence (D−2)", make(F), F, out, n_jobs=1)
