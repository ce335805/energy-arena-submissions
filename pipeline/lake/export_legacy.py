"""Transition bridge: silver → data/long-compatible files, so the research code (and the current forecasters) keep
reading their old caches while the lake is the source of truth. Delete once research reads the lake directly.

Values are the latest known (no cutoff). Files are written atomically and only for series that have data.

    python -m pipeline.lake.export_legacy [file ...]
"""
from __future__ import annotations
import os
import re
import sys
from pathlib import Path

import pandas as pd

from . import paths, store
from .backfill import CAPACITY, SIMPLE

COLUMN_NAME = {
    "load_entsoe.csv": "load_entsoe", "load_smard.csv": "load_mw", "load_forecast_entsoe.csv": "load_forecast_entsoe",
    "solar_entsoe.csv": "solar_entsoe", "solar_forecast_entsoe.csv": "solar_forecast_entsoe",
    "smard_solar.csv": "solar", "smard_wind_onshore.csv": "wind_onshore", "smard_wind_offshore.csv": "wind_offshore",
    "wind_onshore_forecast_entsoe.csv": "wind_onshore_forecast_entsoe",
    "wind_offshore_forecast_entsoe.csv": "wind_offshore_forecast_entsoe",
    "da_price_entsoe.csv": "eur_mwh", "temperature_long.csv": "temp_c",
}
MULTI = {  # file → (column → series id), in legacy column order
    "da_price_neighbours.csv": {z: f"price.da.{z}" for z in ["FR", "NL", "BE", "AT", "CH", "CZ", "PL", "DK_1", "NO_2"]},
    "fuel_yahoo.csv": {"gas_ttf": "fuel.gas_ttf", "co2": "fuel.co2"},
    "temperature_dayahead.csv": {"previous_day1": "wx.temperature_2m.d1.pop8", "previous_day2": "wx.temperature_2m.d2.pop8"},
}
# silver stores no NaN; files whose consumers rely on a regular grid are re-expanded to it (start = legacy download start)
GRID = {"temperature_dayahead.csv": (pd.Timestamp("2021-01-01", tz="UTC"), "1h")}
WEATHER = {"solar_weather_dayahead.parquet": ("weather_solar", "solar_points"),
           "solar_mastr_grid_weather_dayahead.parquet": ("weather_solar_grid", "solar_grid_points"),
           "wind_onshore_weather_dayahead.parquet": ("weather_wind_onshore", "wind_onshore_points"),
           "wind_offshore_weather_dayahead.parquet": ("weather_wind_offshore", "wind_offshore_points")}
WX = re.compile(r"^wx\.(?P<var>[a-z0-9_]+)\.d(?P<n>\d)\.(?P<set>[a-z_]+)\.(?P<point>.+)$")


_SOURCES: list[str] | None = None        # set by export(sources=…): restrict to rows of these sources


def _latest(table: str, series_ids: list[str] | None = None) -> pd.DataFrame:
    f = [("series_id", "in", series_ids)] if series_ids else []
    if _SOURCES:
        f.append(("source", "in", _SOURCES))
    t = store.read_table(table, filters=f or None)
    if t.empty:
        return t
    return t.sort_values("known_at", kind="stable").drop_duplicates(["series_id", "valid_time"], keep="last")


def _wide(table: str, ids: dict[str, str]) -> pd.DataFrame:
    t = _latest(table, list(ids.values()))
    if t.empty:
        return pd.DataFrame()
    w = t.pivot(index="valid_time", columns="series_id", values="value").sort_index()
    w = w.rename(columns={v: k for k, v in ids.items()})
    w.index.name = None; w.columns.name = None
    return w[[c for c in ids if c in w.columns]]


def _weather_columns(dataset: str, have) -> list[str]:
    """Full legacy column grid (point-major, then variable, then lead), so all-NaN columns survive the round trip;
    columns in silver but not in the grid (point set changed) are kept at the end."""
    from .ingest import openmeteo
    try:
        pts = openmeteo.points(openmeteo.DATASETS[dataset]["set"])["name"]
    except FileNotFoundError:
        return list(have)
    grid = [f"{v}_previous_day{k}|{p}" for p in pts for v in openmeteo.DATASETS[dataset]["vars"] for k in (1, 2)]
    return grid + [c for c in have if c not in set(grid)]


def _write_csv(df: pd.DataFrame, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    df.to_csv(tmp)
    os.replace(tmp, p)


def _export_one(name: str, out: Path) -> Path | None:
    from . import catalog
    p = out / name
    if name in SIMPLE:
        sid = SIMPLE[name]
        w = _wide(catalog.get(sid).table, {COLUMN_NAME[name]: sid})
        if w.empty:
            return None
        _write_csv(w, p)
    elif name in CAPACITY:
        w = _wide("power", {"capacity_mw": CAPACITY[name]})
        if w.empty:
            return None
        w.index = w.index.tz_convert("Europe/Berlin").year
        _write_csv(w, p)
    elif name in MULTI:
        ids = MULTI[name]
        w = _wide(catalog.get(next(iter(ids.values()))).table, ids)
        if w.empty:
            return None
        if name in GRID:
            start, freq = GRID[name]
            w = w.reindex(pd.date_range(min(start, w.index[0]), w.index[-1], freq=freq))
        if name == "fuel_yahoo.csv":
            w.index = w.index.tz_convert("Europe/Berlin").strftime("%Y-%m-%d")
        _write_csv(w, p)
    elif name in WEATHER:
        table, dataset = WEATHER[name]
        t = _latest(table)
        if t.empty:
            return None
        m = t.series_id.str.extract(WX)
        t = t.assign(col=m["var"] + "_previous_day" + m["n"] + "|" + m["point"])
        w = t.pivot(index="valid_time", columns="col", values="value").sort_index()
        w.index.name = None; w.columns.name = None
        store.atomic_write_parquet(w.reindex(columns=_weather_columns(dataset, w.columns)), p)
    else:
        raise KeyError(name)
    return p


def _export_outages(out: Path) -> list[Path]:
    t = store.read_table("outages")
    written = []
    for zone, z in t.groupby("zone"):
        legacy = pd.DataFrame({
            "created": z.known_at, "mrid": z.event_id, "revision": z.revision, "docstatus": z.docstatus,
            "businesstype": z.businesstype, "plant_type": z.plant_type, "production_resource_id": z.unit_id,
            "production_resource_name": z.unit, "nominal_power": z.nominal_mw, "avail_qty": z.available_mw,
            "start": z.start, "end": z.end}).reset_index(drop=True)
        p = out / "outages" / f"{zone}_lake.parquet"          # picked up by market_data.outages() next to the month files
        store.atomic_write_parquet(legacy, p, None)
        written.append(p)
    return written


MARKER = ".written_by_export_legacy"   # backfill refuses folders with this marker (would back-date live values)


def export(files: list[str] | None = None, out_dir: Path | None = None, sources: list[str] | None = None) -> list[Path]:
    """sources=["legacy"] exports only backfilled rows (migration parity check); default = all sources, latest value."""
    global _SOURCES
    _SOURCES = sources
    try:
        return _export(files, out_dir)
    finally:
        _SOURCES = None


def _export(files: list[str] | None, out_dir: Path | None) -> list[Path]:
    out = out_dir or paths.LEGACY
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text(pd.Timestamp.now(tz="UTC").isoformat())
    names = files or [*SIMPLE, *CAPACITY, *MULTI, *WEATHER]
    written = [p for n in names if n != "outages" for p in [_export_one(n, out)] if p is not None]
    if files is None or "outages" in files:
        written += _export_outages(out)
    return written


if __name__ == "__main__":
    from ..locking import lock
    with lock():
        for p in export(sys.argv[1:] or None):
            print(f"  wrote {p}")
