"""
Weather realism study. Three settings for the temperature input (HDD) of the MLP:

  A  actual → actual      train on actual temp, predict with actual temp   (what we did so far: 'oracle')
  B  actual → forecast    train on actual temp, predict with the archived day-ahead forecast
  C  forecast → forecast  train on archived forecasts too (hybrid: actuals where no archive, i.e. before ~2021/22)

Metrics: TEST (28 d) and pooled RMSE over the 4 validation blocks, 8 seeds each (paired across settings).
Note the forecast archive only exists from 2022 (2021 partly); '2020+' windows are hybrid in setting C.
"""
import sys
from datetime import timedelta
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
HERE = Path(__file__).parent
from multival import BLOCKS, STARTS, _load       # noqa: E402

CONFIGS = [("05c +lags (level)", "2020+"), ("05c +lags (level)", "2022+"), ("05b +weather+daylight", "2022+")]
SETTINGS = ["A actual→actual", "B actual→forecast", "C forecast→forecast"]
RUNS = range(8)


def job(a):
    (vn, sn), setting, r = a
    m = _load(); m.SEED_OFFSET = 100 * (r + 1)
    F = m.features.build(); Yd = F["Y"].copy(); Yd.index = Yd.index.date
    Ff = dict(F); Ff["weather"] = m.features.forecast_weather(F)
    F_train, F_pred = {"A": (F, None), "B": (F, Ff), "C": (Ff, Ff)}[setting[0]]
    g, dl = m.VARIANTS[vn]; st = STARTS[sn]
    blocks = [m.evaluate(F_train, Yd, g, st, dl, [d0 + timedelta(days=i) for i in range(28)], F_pred)[0] for d0 in BLOCKS.values()]
    test, bias = m.evaluate(F_train, Yd, g, st, dl, m.TEST, F_pred)
    out = {"variant": vn, "start": sn, "setting": setting, "run": r, "test_rmse": test, "test_bias": bias,
           "val_long": float(np.sqrt(np.mean(np.square(blocks))))}
    print(out, flush=True); return out


if __name__ == "__main__":
    jobs = [(c, s, r) for c in CONFIGS for s in SETTINGS for r in RUNS]
    with Pool(4) as p:
        pd.DataFrame(p.map(job, jobs, chunksize=1)).to_csv(HERE / "results_weather.csv", index=False)
