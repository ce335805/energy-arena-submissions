"""Energy-Charts prices → silver. DE_LU keeps native resolution (same series as ENTSO-E, used as fallback);
neighbours are stored as hourly means, as in the legacy history and the research features."""
from __future__ import annotations
import pandas as pd

from .common import timeseries


def to_clean(dataset: str, raw: pd.DataFrame, meta: dict, fetched_at) -> pd.DataFrame:
    if not dataset.startswith("price_da_"):
        raise KeyError(dataset)
    zone = dataset.removeprefix("price_da_")
    s = pd.Series(pd.to_numeric(raw["price"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(raw["unix_seconds"], unit="s", utc=True)).dropna()
    s = s[~s.index.duplicated()].sort_index()
    if zone != "DE_LU":
        s = s.resample("1h").mean().dropna()
    return timeseries(f"price.da.{zone}", s, pd.Timestamp(fetched_at), meta.get("source", "energycharts"), fetched_at)
