"""
Window study (ENTSO-E data, 2018-10 → now): 10 seeds per training-window start. Seed study: how much of an RMSE number is pure randomness (weight initialisation + shuffling)?
Same data, same features, same protocol; only the random seeds change (10 runs).
Reported per run: TEST rmse and pooled rmse over the 4 validation blocks (as in multival.py).
"""
import sys, importlib.util
from datetime import timedelta
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
HERE = Path(__file__).parent
from multival import BLOCKS, STARTS, _load       # noqa: E402

CONFIGS = [("05c +lags (level)", s, 3) for s in ("2018-10+", "2019+", "2020+", "2022+")]
RUNS = range(10)


def job(a):
    (vn, sn, nseeds), r = a
    m = _load(); m.SEED_OFFSET, m.SEEDS = 100 * (r + 1), nseeds
    F = m.features.build(); Yd = F["Y"].copy(); Yd.index = Yd.index.date
    g, dl = m.VARIANTS[vn]; st = STARTS[sn]
    blocks = [m.evaluate(F, Yd, g, st, dl, [d0 + timedelta(days=i) for i in range(28)])[0] for d0 in BLOCKS.values()]
    test, bias = m.evaluate(F, Yd, g, st, dl, m.TEST)
    out = {"variant": vn, "start": sn, "nets": nseeds, "run": r, "test_rmse": test, "test_bias": bias,
           "val_long": float(np.sqrt(np.mean(np.square(blocks))))}
    print(out, flush=True); return out


if __name__ == "__main__":
    jobs = [(c, r) for c in CONFIGS for r in RUNS]
    with Pool(4) as p:
        pd.DataFrame(p.map(job, jobs, chunksize=1)).to_csv(HERE / "results_windows.csv", index=False)
