"""
Reference — the TSOs' own day-ahead solar forecast (ENTSO-E 14.1.D), published before the deadline.
Not our model: it shows what professional forecasters (with far more data: satellite, plant registry,
several weather models) achieve. Fallback to D−2 persistence if a day is missing.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

HERE = Path(__file__).parent


def make(F):
    T, Y = F["TSO"], F["Y"]
    def factory():
        def f(D):
            t = T.loc[D].values
            return t if np.isfinite(t).all() else Y.loc[D - pd.Timedelta(days=2)].values
        return f
    return factory


if __name__ == "__main__":
    F = C.build(); C.final("ref TSO day-ahead forecast (ENTSO-E)", make(F), F, HERE, n_jobs=1)
