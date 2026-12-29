"""
Our own day-ahead load forecast as a replacement for the TSO load forecast (ENTSO-E 6.1.B) in wind 09+RL and
price 04/05: load model 16's Chronos BASE (hourly Chronos-3-small, 728 d context up to D−2, HDD + holiday
covariates, mean-preserving spline → 15 min), WITHOUT the MLP correction, because the base exists walk-forward for
every day (needed as training history), the MLP correction would need ~150 weekly refits.

    data/long/load_forecast_own16.csv     index = local date, columns 0..95 (MW), day × 96 like data.to_daily_matrix

Known at both deadlines: context ends at D−2. Sources (union, newest wins): research/load/16_chronos_adaptive/cache
and pipeline/artifacts/load (live runs add the newest days).
Usage: python -m shared.own_load        (re-export after new days were computed)
"""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "long" / "load_forecast_own16.csv"
NAME = "chronos-3-small_u24_728d.npz"
TABLES = [ROOT / "research" / "load" / "16_chronos_adaptive" / "cache" / NAME, ROOT / "pipeline" / "artifacts" / "load" / NAME]


def export(until=None) -> pd.DataFrame:
    sys.path.insert(0, str(ROOT / "research"))
    from shared import features
    s = importlib.util.spec_from_file_location("m16_export", ROOT / "research/load/16_chronos_adaptive/model.py")
    argv = sys.argv; sys.argv = ["x"]
    m16 = importlib.util.module_from_spec(s); s.loader.exec_module(m16); sys.argv = argv
    T = {}
    for p in TABLES:
        if p.exists(): T.update(np.load(p, allow_pickle=True)["t"].item())
    F = features.build(refresh=False, until=until)
    T = {i: v for i, v in T.items() if i < len(F["days"])}
    B = m16.base_matrix(F, T, "u24")
    M = pd.DataFrame(B, index=pd.Index(F["days"].date, name="day")).dropna()
    M.columns = range(96); M.round(1).to_csv(OUT)
    print(f"own load forecast: {len(M)} days {M.index[0]} → {M.index[-1]} → {OUT.name}")
    return M


def daily(days: pd.DatetimeIndex) -> pd.DataFrame:
    """day × 96 own load forecast (MW) on the given days (NaN where missing)."""
    M = pd.read_csv(OUT, index_col=0); M.index = pd.DatetimeIndex(pd.to_datetime(M.index)); M.columns = range(96)
    return M.reindex(days)


if __name__ == "__main__":
    export()
