"""SMARD raw frames → silver rows. Values are MWh per quarter-hour → ×4 = average MW."""
from __future__ import annotations
import pandas as pd

from .common import timeseries

SERIES = {
    "load_actual": "load.actual.smard",
    "load_forecast_tso": "load.forecast.tso",
    "solar_actual": "solar.actual.smard",
    "wind_onshore_actual": "wind_onshore.actual.smard",
    "wind_offshore_actual": "wind_offshore.actual.smard",
}


def to_clean(dataset: str, raw: pd.DataFrame, meta: dict, fetched_at) -> pd.DataFrame:
    if dataset not in SERIES:
        raise KeyError(dataset)
    local = pd.to_datetime(raw["start"], format="%b %d, %Y %I:%M %p")
    # autumn DST: the 02:00–02:45 wall-clock quarter-hours appear twice → infer from order
    vt = pd.DatetimeIndex(local).tz_localize("Europe/Berlin", ambiguous="infer", nonexistent="shift_forward")
    v = pd.to_numeric(raw["value"].str.replace(",", "", regex=False), errors="coerce") * 4.0
    s = pd.Series(v.to_numpy(), index=vt.tz_convert("UTC")).dropna()
    return timeseries(SERIES[dataset], s, pd.Timestamp(fetched_at), meta.get("source", "smard"), fetched_at)
