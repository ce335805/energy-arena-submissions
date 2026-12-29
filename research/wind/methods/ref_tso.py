"""Reference — the TSOs' own day-ahead wind forecast (ENTSO-E 14.1.D). Fallback D−2 persistence if missing."""
import numpy as np, pandas as pd
import common as C


def make(F):
    T, Y = F["TSO"], F["Y"]
    def factory():
        def f(D):
            t = T.loc[D].values
            return t if np.isfinite(t).all() else Y.loc[D - pd.Timedelta(days=2)].values
        return f
    return factory


def main(kind, out):
    F = C.build(kind); C.final("ref TSO day-ahead forecast (ENTSO-E)", make(F), F, out, n_jobs=1)
