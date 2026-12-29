"""ENTSO-E Transparency Platform (DE_LU). Uses entsoe-py; the raw frame is its parsed output with UTC index
and flattened column names. Ported from research/shared/entsoe_data.py and market_data.py."""
from __future__ import annotations
import time
from datetime import date

import pandas as pd

from .. import env

TZ = "Europe/Berlin"
ZONE = "DE_LU"
PSR = {"solar": "B16", "wind_onshore": "B19", "wind_offshore": "B18"}

DATASETS = {
    "load_actual":                {"window": (3, 1)},
    "solar_actual":               {"window": (14, 1)},      # published ~2 days late, revised afterwards
    "price_da_DE_LU":             {"window": (3, 2)},       # tomorrow's auction result after ~12:45
    "load_forecast_tso":          {"window": (3, 2)},
    "solar_forecast_tso":         {"window": (3, 2)},
    "wind_onshore_forecast_tso":  {"window": (3, 2)},
    "wind_offshore_forecast_tso": {"window": (3, 2)},
    "capacity_solar":             {"window": (0, 1)},       # declared once per year
    "capacity_wind_onshore":      {"window": (0, 1)},
    "capacity_wind_offshore":     {"window": (0, 1)},
    "outages_DE_LU":              {"window": (31, 31), "table": "outages"},
    "outages_FR":                 {"window": (31, 31), "table": "outages"},
}


def _client():
    from entsoe import EntsoePandasClient
    return EntsoePandasClient(api_key=env.get("ENTSOE_API_KEY"))


def _frame(x) -> pd.DataFrame:
    df = x.to_frame("value") if isinstance(x, pd.Series) else x.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" | ".join(map(str, c)) for c in df.columns]
    df.columns = [str(c) for c in df.columns]
    if isinstance(df.index, pd.DatetimeIndex):
        df.index = df.index.tz_convert("UTC")
    return df


def _retry(fn, n: int = 3):
    for a in range(n):
        try:
            return fn()
        except Exception:
            if a == n - 1:
                raise
            time.sleep(10 * (a + 1))


def fetch(dataset: str, start: date, end: date) -> tuple[pd.DataFrame, dict]:
    a, b = pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ)
    c = _client()
    meta = {"api": "entsoe-py", "dataset": dataset, "params": {"zone": ZONE, "start": a.isoformat(), "end": b.isoformat()}}
    if dataset == "load_actual":
        x = _retry(lambda: c.query_load(ZONE, start=a, end=b))
    elif dataset == "solar_actual":
        x = _retry(lambda: c.query_generation(ZONE, start=a, end=b, psr_type=PSR["solar"]))
    elif dataset == "price_da_DE_LU":
        x = _retry(lambda: c.query_day_ahead_prices(ZONE, start=a, end=b))
    elif dataset == "load_forecast_tso":
        x = _retry(lambda: c.query_load_forecast(ZONE, start=a, end=b))
    elif dataset.endswith("_forecast_tso"):
        kind = dataset.removesuffix("_forecast_tso")
        x = _retry(lambda: c.query_wind_and_solar_forecast(ZONE, start=a, end=b, psr_type=PSR[kind]))
    elif dataset.startswith("capacity_"):
        kind = dataset.removeprefix("capacity_"); y = b.year
        meta["params"] |= {"year": y, "psr_type": PSR[kind]}
        x = _retry(lambda: c.query_installed_generation_capacity(
            ZONE, start=pd.Timestamp(f"{y}-01-01", tz=TZ), end=pd.Timestamp(f"{y}-12-31", tz=TZ), psr_type=PSR[kind]))
        x = _frame(x); x.index = pd.DatetimeIndex([pd.Timestamp(f"{y}-01-01", tz=TZ).tz_convert("UTC")] * len(x))
        return x, meta
    elif dataset.startswith("outages_"):
        zone = dataset.removeprefix("outages_"); meta["params"]["zone"] = zone
        x = _retry(lambda: c.query_unavailability_of_generation_units(zone, start=a, end=b))
        if x is None or len(x) == 0:
            return pd.DataFrame(), meta
        d = x.reset_index().rename(columns={"index": "created", "created_doc_time": "created"})
        for k in d.columns:
            if pd.api.types.is_datetime64_any_dtype(d[k]):
                d[k] = pd.to_datetime(d[k], utc=True)
            elif d[k].dtype == object:
                d[k] = d[k].astype(str)
        return d, meta
    else:
        raise KeyError(dataset)
    return _frame(x), meta
