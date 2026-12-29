"""
Solar 00 — naive persistence: ŷ_D = Y_{D−2} (the latest complete day at the deadline; solar has no weekly cycle).
The floor every other method must beat. No weather, no training.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

HERE = Path(__file__).parent


def make(F):
    Y = F["Y"]
    def factory():
        def f(D):
            for lag in range(2, 9):                                  # skip incomplete days
                y = Y.loc[D - pd.Timedelta(days=lag)].values
                if np.isfinite(y).all(): return y
        return f
    return factory


if __name__ == "__main__":
    F = C.build(); C.final("00 naive persistence (D−2)", make(F), F, HERE, n_jobs=1)
