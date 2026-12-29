"""ENTSO-E raw frames → silver rows. Live fetches are known at fetch time."""
from __future__ import annotations
import pandas as pd

from .common import pick, timeseries

SERIES = {
    "load_actual": ("load.actual.entsoe", ("Actual Load",)),
    "solar_actual": ("solar.actual.entsoe", ("Solar | Actual Aggregated", "Solar")),
    "price_da_DE_LU": ("price.da.DE_LU", ("value",)),
    "load_forecast_tso": ("load.forecast.tso", ("Forecasted Load",)),
    "solar_forecast_tso": ("solar.forecast.tso", ("Solar",)),
    "wind_onshore_forecast_tso": ("wind_onshore.forecast.tso", ("Wind Onshore",)),
    "wind_offshore_forecast_tso": ("wind_offshore.forecast.tso", ("Wind Offshore",)),
    "capacity_solar": ("solar.capacity.entsoe", ("Solar",)),
    "capacity_wind_onshore": ("wind_onshore.capacity.entsoe", ("Wind Onshore",)),
    "capacity_wind_offshore": ("wind_offshore.capacity.entsoe", ("Wind Offshore",)),
}


def _outages(zone: str, raw: pd.DataFrame, source: str, fetched_at) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(columns=["event_id"])
    num = lambda c: pd.to_numeric(raw.get(c), errors="coerce").astype(float)
    return pd.DataFrame({
        "event_id": raw["mrid"].astype(str), "revision": pd.to_numeric(raw["revision"]).astype("int64"), "zone": zone,
        "docstatus": raw.get("docstatus", "").astype(str), "businesstype": raw.get("businesstype", "").astype(str),
        "plant_type": raw.get("plant_type", "").astype(str), "unit_id": raw.get("production_resource_id", "").astype(str),
        "unit": raw.get("production_resource_name", "").astype(str),
        "nominal_mw": num("nominal_power"), "available_mw": num("avail_qty"),
        "start": pd.to_datetime(raw["start"], utc=True), "end": pd.to_datetime(raw["end"], utc=True),
        "known_at": pd.to_datetime(raw["created"], utc=True),            # ENTSO-E publication time of the notice
        "source": source, "ingested_at": pd.Timestamp(fetched_at),
    }).reset_index(drop=True)


def to_clean(dataset: str, raw: pd.DataFrame, meta: dict, fetched_at) -> pd.DataFrame:
    source = meta.get("source", "entsoe")
    if dataset.startswith("outages_"):
        return _outages(dataset.removeprefix("outages_"), raw, source, fetched_at)
    if dataset not in SERIES:
        raise KeyError(dataset)
    sid, cols = SERIES[dataset]
    v = pick(raw, *cols).dropna()
    return timeseries(sid, v, pd.Timestamp(fetched_at), source, fetched_at)
