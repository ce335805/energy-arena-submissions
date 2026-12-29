"""Yahoo daily closes → silver. valid_time = trading date 00:00 Europe/Berlin; known_at = min(rule, fetched_at)
(rule: 22:00 local on the trading day, after the close)."""
from __future__ import annotations
import pandas as pd

from .. import catalog
from .common import timeseries


def to_clean(dataset: str, raw: pd.DataFrame, meta: dict, fetched_at) -> pd.DataFrame:
    sid = f"fuel.{dataset}"
    catalog.get(sid)                                            # KeyError for unknown datasets
    t = pd.to_datetime(raw["timestamp"], unit="s", utc=True).dt.tz_convert("Europe/Berlin").dt.normalize()
    s = pd.Series(pd.to_numeric(raw["close"], errors="coerce").to_numpy(), index=pd.DatetimeIndex(t).tz_convert("UTC")).dropna()
    s = s[~s.index.duplicated(keep="last")]
    rule = catalog.get(sid).known_at(s.index)
    known = rule.where(rule < pd.Timestamp(fetched_at), pd.Timestamp(fetched_at))
    return timeseries(sid, s, known, meta.get("source", "yahoo"), fetched_at)
