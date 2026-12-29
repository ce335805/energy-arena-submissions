"""Point-in-time reads: what was known at a cutoff.

For every valid_time, take the row with the latest known_at ≤ cutoff (cutoff=None → everything known now).
Reading one year of a 15-min series takes well under a second (predicate pushdown on series_id and valid_time).
"""
from __future__ import annotations
import pandas as pd

from . import catalog, store


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def series(series_id: str, start, end, cutoff=None, purpose: str = "model") -> pd.Series:
    """Values of one series for valid_time in [start, end), as known at cutoff. UTC index, name = series_id.
    purpose="model" refuses benchmark-only series (model_input: false, the TSO forecasts); use "benchmark" for them."""
    s = catalog.get(series_id)
    if not s.model_input and purpose != "benchmark":
        raise ValueError(f"{series_id} is benchmark-only (model_input: false); read it with purpose='benchmark'")
    filters = [("series_id", "=", series_id), ("valid_time", ">=", _utc(start)), ("valid_time", "<", _utc(end))]
    if cutoff is not None:
        filters.append(("known_at", "<=", _utc(cutoff)))
    t = store.read_table(s.table, filters=filters)
    if t.empty:
        return pd.Series(dtype=float, name=series_id, index=pd.DatetimeIndex([], tz="UTC", name="valid_time"))
    t = t.sort_values(["valid_time", "known_at"], kind="stable").drop_duplicates("valid_time", keep="last")
    out = pd.Series(t["value"].to_numpy(), index=pd.DatetimeIndex(t["valid_time"], name="valid_time"), name=series_id)
    return out


def frame(series_ids: list[str], start, end, cutoff=None, purpose: str = "model") -> pd.DataFrame:
    """Several series side by side (outer-joined on valid_time; missing values are NaN)."""
    cols = [series(i, start, end, cutoff, purpose) for i in series_ids]
    return pd.concat(cols, axis=1).sort_index()[series_ids]


def events(table: str, zone: str, cutoff=None) -> pd.DataFrame:
    """Latest revision of every event in a zone that was published at or before cutoff (all its periods)."""
    filters = [("zone", "=", zone)]
    if cutoff is not None:
        filters.append(("known_at", "<=", _utc(cutoff)))
    t = store.read_table(table, filters=filters)
    latest = t.groupby("event_id")["revision"].transform("max")
    return t[t.revision == latest].sort_values(["event_id", "start"], kind="stable").reset_index(drop=True)
