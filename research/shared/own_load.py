"""
Our own day-ahead load forecast as a replacement for the TSO load forecast (ENTSO-E 6.1.B) in wind 09+RL and
price 04/05: load model 16's Chronos BASE (hourly Chronos-3-small, 728 d context up to D−2, HDD + holiday
covariates, mean-preserving spline → 15 min), WITHOUT the MLP correction, because the base exists walk-forward for
every day (needed as training history), the MLP correction would need ~150 weekly refits.

    silver: forecast.load.m16_base.s00 … s95 (table own_forecasts), one daily series per wall-clock slot,
            valid_time = local midnight of the day; daily() returns day × 96 like data.to_daily_matrix

Known at both deadlines: context ends at D−2. Sources (union, newest wins): research/load/16_chronos_adaptive/cache
and pipeline/artifacts/load (live runs add the newest days).
Usage: python -m shared.own_load        (re-export after new days were computed)
"""
from __future__ import annotations
import importlib.util, sys
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TZ = "Europe/Berlin"
TABLE = "own_forecasts"
SERIES = [f"forecast.load.m16_base.s{k:02d}" for k in range(96)]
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
    M = pd.DataFrame(B, index=pd.DatetimeIndex(F["days"])).dropna().round(1)
    M.columns = range(96)
    added = save(M, pd.Timestamp.now(tz="UTC"))
    print(f"own load forecast: {len(M)} days {M.index[0].date()} → {M.index[-1].date()}, {added} new values in silver")
    return M


def rows(M: pd.DataFrame, known_at, source: str = "pipeline") -> pd.DataFrame:
    """day × 96 (index = local dates) → silver rows. known_at: scalar or one value per day (aligned with M.index)."""
    days = pd.DatetimeIndex(pd.to_datetime(M.index))
    vt = days.tz_localize(TZ).tz_convert("UTC")
    scalar = isinstance(known_at, (pd.Timestamp, str))
    ka = pd.DatetimeIndex([pd.Timestamp(known_at)] * len(days) if scalar else known_at).tz_convert("UTC")
    parts = [pd.DataFrame({"series_id": SERIES[k], "valid_time": vt, "value": M.iloc[:, k].to_numpy(dtype=float),
                           "known_at": ka}) for k in range(96)]
    out = pd.concat(parts, ignore_index=True).dropna(subset=["value"])
    return out.assign(source=source, ingested_at=pd.Timestamp.now(tz="UTC"))


def save(M: pd.DataFrame, known_at, source: str = "pipeline") -> int:
    """Change-only append of a day × 96 matrix to silver (under the lake lock); returns the number of new values."""
    from pipeline import locking
    from pipeline.lake import store
    with locking.lock():
        return store.append_timeseries(TABLE, rows(M, known_at, source))


def daily(days: pd.DatetimeIndex) -> pd.DataFrame:
    """day × 96 own load forecast (MW) on the given days (NaN where missing), latest values from silver."""
    from pipeline.lake import store
    t = store.read_table(TABLE, filters=[("series_id", "in", SERIES)])
    if t.empty:
        raise LookupError("no own load forecast (forecast.load.m16_base.*) in silver: run the load forecaster")
    t = t.sort_values("known_at", kind="stable").drop_duplicates(["series_id", "valid_time"], keep="last")
    M = t.pivot(index="valid_time", columns="series_id", values="value").reindex(columns=SERIES)
    M.index = pd.DatetimeIndex(M.index.tz_convert(TZ).tz_localize(None)); M.index.name = None
    M.columns = range(96)
    return M.reindex(days)


def has_day(D: date) -> bool:
    """True if all 96 slots of day D are in silver."""
    try:
        return bool(daily(pd.DatetimeIndex([pd.Timestamp(D)])).notna().all(axis=1).iloc[0])
    except LookupError:
        return False


if __name__ == "__main__":
    export()
