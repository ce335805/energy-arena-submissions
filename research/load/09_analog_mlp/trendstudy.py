"""Which long-term information helps the net? 09e (+year) vs +level trends vs +trailing residuals.
Two seed sets (offsets 0, 3 → 6 nets per config) to blunt seed noise. Validation = 4 blocks; test = the usual 28 days."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, model as m
from shared.backtest import walk_forward, rmse
F, Yd = m.protocol.load_features(); tab = m.analog_table(F, 5, 30, 3.0)
CONF = {"09e year": ("year",), "09f year+level": ("year", "level"), "09g year+level+trail": ("year", "level", "trail"),
        "09h level only (no year)": ("level",)}
rows = []
for name, parts in CONF.items():
    for off in (0, 3):
        m.SEED_OFFSET = off
        v, per = m.protocol.val_long(lambda: m.make_model(F, tab, parts), Yd)
        r = walk_forward(m.make_model(F, tab, parts), Yd, m.protocol.TEST); e = (r.forecast - r.actual).to_numpy()
        rows.append({"config": name, "seed_offset": off, "val_long": v, **per, "test": rmse(e), "test_bias": e.mean()})
        print({k: (round(x) if not isinstance(x, str) else x) for k, x in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv("results_trend.csv", index=False)
print(pd.DataFrame(rows).groupby("config").mean(numeric_only=True).drop(columns="seed_offset").round(0).to_string())
