"""
Longer validation: 4 blocks × 28 days spread over the year (Christmas/NY, spring, summer, autumn)
instead of one autumn block. Training windows are *relative* to each refit date so every block
is valid. Compares: which configuration would each validation scheme pick, and how does that pick do on TEST?
"""
import sys, importlib.util
from datetime import date, timedelta
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
HERE = Path(__file__).parent
BLOCKS = {"Xmas/NY": date(2025, 12, 15), "spring": date(2026, 3, 2),
          "summer": date(2026, 6, 1), "autumn": date(2026, 10, 16)}
STARTS = {"2018-10+": "2018-10-08", "2019+": "2019-01-01", "2020+": "2020-01-08", "2022+": "2022-01-01", "2023+": "2023-01-01", "last 365d": 365}


def _load():
    spec = importlib.util.spec_from_file_location("m", HERE / "model.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def job(vn):
    m = _load(); F = m.features.build(); Yd = F["Y"].copy(); Yd.index = Yd.index.date
    g, dl = m.VARIANTS[vn]; rows = []
    for sn, st in STARTS.items():
        r = {"variant": vn, "start": sn}
        for b, d0 in BLOCKS.items():
            r[b], _ = m.evaluate(F, Yd, g, st, dl, [d0 + timedelta(days=i) for i in range(28)])
        r["test_rmse"], r["test_bias"] = m.evaluate(F, Yd, g, st, dl, m.TEST)
        rows.append(r); print(vn, sn, {k: round(v) for k, v in r.items() if isinstance(v, float)}, flush=True)
    return rows


if __name__ == "__main__":
    m = _load()
    with Pool(4) as p:
        R = pd.DataFrame([r for rows in p.map(job, list(m.VARIANTS)) for r in rows])
    R["val_long"] = np.sqrt((R[list(BLOCKS)] ** 2).mean(axis=1))      # pooled RMSE over the 4 blocks
    R.to_csv(HERE / "results_multival.csv", index=False)
