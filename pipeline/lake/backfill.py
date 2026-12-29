"""One-off import of the pre-lake caches (data/long) into bronze (as received) and silver.

known_at = min(catalog rule, file modification time): a value cannot have been known later than when we stored it,
and for history the rule (publication lag / forecast issue time) is the better estimate.

    python -m pipeline.lake.backfill [--run]          (default: dry run, prints the summary)
    python -m pipeline.lake.backfill --seed-points    (weather point reference snapshots from the research constants)
"""
from __future__ import annotations
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import catalog, paths, reference, store
from .clean import entsoe as clean_entsoe
from .clean import openmeteo as clean_openmeteo
from .clean.common import timeseries

SIMPLE = {
    "load_entsoe.csv": "load.actual.entsoe", "load_smard.csv": "load.actual.smard",
    "load_forecast_entsoe.csv": "load.forecast.tso",
    "solar_entsoe.csv": "solar.actual.entsoe", "solar_forecast_entsoe.csv": "solar.forecast.tso",
    "smard_solar.csv": "solar.actual.smard", "smard_wind_onshore.csv": "wind_onshore.actual.smard",
    "smard_wind_offshore.csv": "wind_offshore.actual.smard",
    "wind_onshore_forecast_entsoe.csv": "wind_onshore.forecast.tso",
    "wind_offshore_forecast_entsoe.csv": "wind_offshore.forecast.tso",
    "da_price_entsoe.csv": "price.da.DE_LU", "temperature_long.csv": "wx.temperature_2m.pop8",
}
CAPACITY = {"solar_capacity_entsoe.csv": "solar.capacity.entsoe",
            "wind_onshore_capacity_entsoe.csv": "wind_onshore.capacity.entsoe",
            "wind_offshore_capacity_entsoe.csv": "wind_offshore.capacity.entsoe"}
COLUMNS = {
    "da_price_neighbours.csv": lambda c: f"price.da.{c}",
    "fuel_yahoo.csv": lambda c: f"fuel.{c}",
    "temperature_dayahead.csv": lambda c: f"wx.temperature_2m.d{c[-1]}.pop8",
}
WEATHER = {"solar_weather_dayahead.parquet": "solar_points",
           "solar_mastr_grid_weather_dayahead.parquet": "solar_grid_points",
           "wind_onshore_weather_dayahead.parquet": "wind_onshore_points",
           "wind_offshore_weather_dayahead.parquet": "wind_offshore_points"}
OWN_LOAD = "load_forecast_own16.csv"
REFERENCE = {"holidays.csv": "holidays", "school_holidays.csv": "school_holidays"}


def _mtime(p: Path) -> pd.Timestamp:
    return pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC").floor("s")


def _rows(sid: str, s: pd.Series, mtime: pd.Timestamp) -> pd.DataFrame:
    s = pd.to_numeric(s, errors="coerce").dropna()
    rule = catalog.get(sid).known_at(s.index)
    return timeseries(sid, s, rule.where(rule < mtime, mtime), "legacy", mtime)


def _utc_index(idx) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(idx, utc=True))


def _local_days(idx) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(idx)).tz_localize("Europe/Berlin").tz_convert("UTC")


def _own_load(df: pd.DataFrame, mtime: pd.Timestamp) -> pd.DataFrame:
    """day × 96 local slots → 15-min UTC rows; known at the D−1 18:00 Berlin deadline (simulated issue time)."""
    out = []
    for day, row in df.iterrows():
        start = pd.Timestamp(day)
        local = pd.date_range(start, periods=96, freq="15min")
        vt = local.tz_localize("Europe/Berlin", ambiguous=False, nonexistent="shift_forward")
        s = pd.Series(row.to_numpy(dtype=float), index=vt.tz_convert("UTC"))
        s = s[~s.index.duplicated()].dropna()
        deadline = (start - pd.Timedelta(days=1) + pd.Timedelta(hours=18)).tz_localize("Europe/Berlin").tz_convert("UTC")
        out.append(timeseries("forecast.load.own", s, min(deadline, mtime), "legacy", mtime))
    return pd.concat(out, ignore_index=True)


def _convert(p: Path) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    """(raw frame as read, clean rows) for one legacy file; clean rows may be timeseries or events."""
    name, mtime = p.name, _mtime(p)
    if p.suffix == ".csv":
        raw = pd.read_csv(p, index_col=0)
    else:
        raw = pd.read_parquet(p)
    if name in SIMPLE:
        s = raw.iloc[:, 0]; s.index = _utc_index(s.index)
        return raw, _rows(SIMPLE[name], s, mtime)
    if name in CAPACITY:
        s = raw.iloc[:, 0]; s.index = _local_days([f"{int(y)}-01-01" for y in s.index])
        return raw, _rows(CAPACITY[name], s, mtime)
    if name in COLUMNS:
        idx = _local_days(raw.index) if name == "fuel_yahoo.csv" else _utc_index(raw.index)
        parts = [_rows(COLUMNS[name](c), pd.Series(raw[c].to_numpy(), index=idx), mtime) for c in raw.columns]
        return raw, pd.concat(parts, ignore_index=True)
    if name in WEATHER:
        return raw, clean_openmeteo.to_clean(WEATHER[name], raw, {"source": "legacy"}, mtime)
    if name == OWN_LOAD:
        return raw, _own_load(raw, mtime)
    if p.parent.name == "outages":
        zone = name.rsplit("_", 1)[0]
        ev = clean_entsoe.to_clean(f"outages_{zone}", raw.reset_index(drop=True), {"source": "legacy"}, mtime)
        return raw, ev
    return None, pd.DataFrame()


def files(legacy_dir: Path) -> list[Path]:
    known = set(SIMPLE) | set(CAPACITY) | set(COLUMNS) | set(WEATHER) | {OWN_LOAD}
    out = [p for p in sorted(legacy_dir.iterdir()) if p.name in known]
    out += sorted((legacy_dir / "outages").glob("*.parquet")) if (legacy_dir / "outages").exists() else []
    return out


def import_legacy(legacy_dir: Path | None = None, dry_run: bool = True) -> pd.DataFrame:
    """Import every known legacy file; returns one summary row per file. Only for ORIGINAL legacy files: files the
    bridge (export_legacy) wrote carry silver's latest values with a fresh mtime, so re-importing them would give
    revised values an early known_at (leakage). Such folders are refused."""
    from .export_legacy import MARKER
    legacy_dir = legacy_dir or paths.LEGACY
    if (legacy_dir / MARKER).exists():
        raise RuntimeError(f"{legacy_dir} was written by the bridge (export_legacy); import the original files instead, "
                           "e.g. data/long.bak-2026-12-29")
    rows = []
    for p in files(legacy_dir):
        raw, clean = _convert(p)
        if raw is None:
            continue
        added = 0
        if not dry_run and len(clean):
            try:
                store.write_raw("legacy", p.stem, raw if p.suffix == ".parquet" else raw.reset_index(),
                                {"file": str(p.relative_to(legacy_dir))}, _mtime(p))
            except FileExistsError:
                pass                                               # same file version already in bronze
            if "event_id" in clean.columns:
                added = store.append_events("outages", clean)
            else:
                for table, part in clean.groupby(clean.series_id.map(lambda s: catalog.get(s).table)):
                    added += store.append_timeseries(table, part)
        vt = clean["valid_time"] if "valid_time" in clean else clean.get("start", pd.Series(dtype="datetime64[ns, UTC]"))
        rows.append({"file": str(p.relative_to(legacy_dir)), "series": clean["series_id"].nunique() if "series_id" in clean else 0,
                     "rows": len(clean), "added": added, "min": vt.min() if len(vt) else None, "max": vt.max() if len(vt) else None})
        print(f"  {rows[-1]['file']:45s} rows {len(clean):>10,}  added {added:>10,}", flush=True)
    return pd.DataFrame(rows, columns=["file", "series", "rows", "added", "min", "max"])


def import_reference(legacy_dir: Path | None = None) -> None:
    legacy_dir = legacy_dir or paths.LEGACY
    for f, name in REFERENCE.items():
        p = legacy_dir / f
        if p.exists():
            reference.save(name, pd.read_csv(p), _mtime(p).date())


def seed_points() -> None:
    """Weather point sets (name, lat, lon[, weight]) from the research constants → reference snapshots.
    One-time bridge: after this, pipeline.lake no longer needs the research code for point lists."""
    sys.path.insert(0, str(paths.ROOT / "research"))
    from shared import weather, weather_forecast as wf
    today = date.today()
    reference.save("weather_points_temp", pd.DataFrame(
        [(k, v[0], v[1], v[2]) for k, v in weather.CITIES.items()], columns=["name", "lat", "lon", "weight"]), today)
    reference.save("weather_points_solar", pd.DataFrame(
        [(k, v[0], v[1], v[2], v[3]) for k, v in wf.PV_POINTS.items()], columns=["name", "lat", "lon", "gw", "region"]), today)
    for kind in ("onshore", "offshore"):
        reference.save(f"weather_points_{kind}", pd.DataFrame(
            [(k, v[0], v[1], v[2], v[3]) for k, v in wf.WIND_POINTS[kind].items()], columns=["name", "lat", "lon", "gw", "region"]), today)
    import importlib.util
    spec = importlib.util.spec_from_file_location("pvphys", paths.ROOT / "research/solar/08_pvphys/pvphys.py")
    pv = importlib.util.module_from_spec(spec); sys.path.insert(0, str(paths.ROOT / "research/solar")); spec.loader.exec_module(pv)
    tab, _ = pv.cells(pv.units())
    reference.save("weather_points_solar_grid", tab.reset_index().rename(columns={tab.index.name or "index": "name"})
                   [["name", "lat", "lon", "GW", "region"]].rename(columns={"GW": "gw"}), today)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--seed-points" in args:
        seed_points(); print("weather point snapshots written")
    else:
        from ..locking import lock
        with lock():
            s = import_legacy(dry_run="--run" not in args)
            if "--run" in args:
                import_reference()
        print(s.to_string(index=False))
