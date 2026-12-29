"""Helpers shared by the cleaners."""
from __future__ import annotations
import pandas as pd


def timeseries(series_id: str, values: pd.Series, known_at, source: str, fetched_at) -> pd.DataFrame:
    """Long timeseries rows from a UTC-indexed Series. known_at: scalar or array aligned with values."""
    v = pd.to_numeric(values, errors="coerce").astype(float)
    vt = pd.DatetimeIndex(v.index)
    vt = vt.tz_localize("UTC") if vt.tz is None else vt.tz_convert("UTC")
    return pd.DataFrame({"series_id": series_id, "valid_time": vt, "value": v.to_numpy(),
                         "known_at": known_at, "source": source, "ingested_at": pd.Timestamp(fetched_at)})


def pick(raw: pd.DataFrame, *candidates: str) -> pd.Series:
    """First column whose name equals or starts with one of the candidates (entsoe-py column names vary)."""
    for c in candidates:
        for col in raw.columns:
            if col == c or col.startswith(c):
                return raw[col]
    return raw.iloc[:, 0]
