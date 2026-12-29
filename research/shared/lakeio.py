"""
Research access to the data lake: silver tables → the pandas shapes the research loaders return.

All reads are LATEST values (no information-set cutoff); a missing series raises LookupError instead of returning
an empty frame that would silently turn into NaN features. The lake is filled by `python -m pipeline.lake.ingest.run`
(the only code that downloads data); research never fetches anything itself.

  series(id)               one series, UTC index, name = id
  wide({col: id}, grid)    several series side by side (optionally re-expanded to a regular grid)
  capacity(id)             yearly installed capacity, index = local calendar year (int)
  daily_fuel()             TTF gas + CO₂ daily closes, index = local trading date (naive)
  weather(dataset)         Open-Meteo point archive, columns '<var>_previous_day<N>|<point>' (full point grid)
  outages(zone)            every REMIT message revision, legacy entsoe-py column names
  reference(name)          latest reference snapshot (holidays, school_holidays, weather points, …)
TSO forecasts (model_input: false in the catalog) are only returned with purpose="benchmark".
"""
from __future__ import annotations
import re
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from pipeline.lake import asof, catalog, reference as _reference, store  # noqa: E402

TZ = "Europe/Berlin"
_ALL = (pd.Timestamp("1900-01-01", tz="UTC"), pd.Timestamp("2200-01-01", tz="UTC"))
WEATHER_TABLE = {"solar_points": "weather_solar", "solar_grid_points": "weather_solar_grid",
                 "wind_onshore_points": "weather_wind_onshore", "wind_offshore_points": "weather_wind_offshore"}
_WX = re.compile(r"^wx\.(?P<var>[a-z0-9_]+)\.d(?P<n>\d)\.(?P<set>[a-z_]+)\.(?P<point>.+)$")
OUTAGE_COLUMNS = {"known_at": "created", "event_id": "mrid", "revision": "revision", "docstatus": "docstatus",
                  "businesstype": "businesstype", "plant_type": "plant_type", "unit_id": "production_resource_id",
                  "unit": "production_resource_name", "nominal_mw": "nominal_power", "available_mw": "avail_qty",
                  "start": "start", "end": "end"}


def series(series_id: str, *, purpose: str = "model") -> pd.Series:
    """Whole history of one series (latest value per valid_time). UTC index (unnamed), name = series_id."""
    s = asof.series(series_id, *_ALL, purpose=purpose)
    if s.empty:
        raise LookupError(f"no data for series '{series_id}' in silver (run python -m pipeline.lake.ingest.run)")
    s.index.name = None
    return s


def wide(columns: dict[str, str], *, grid: tuple[pd.Timestamp, str] | None = None,
         purpose: str = "model") -> pd.DataFrame:
    """columns = {column name: series id}, in output order. Outer join on valid_time, sorted.
    grid = (start, freq): re-expand to a regular grid from min(start, first value) to the last value (NaN rows kept;
    silver stores no NaN, consumers that index by position rely on the full grid)."""
    w = pd.concat([series(sid, purpose=purpose).rename(col) for col, sid in columns.items()], axis=1).sort_index()
    if grid is not None:
        start, freq = grid
        w = w.reindex(pd.date_range(min(start, w.index[0]), w.index[-1], freq=freq))
    w.index.name = None
    return w


def capacity(series_id: str) -> pd.Series:
    """Installed capacity [MW] declared for each year; index = local calendar year (int64), name = capacity_mw."""
    s = series(series_id)
    s.index = pd.Index(s.index.tz_convert(TZ).year.astype("int64"))
    return s.rename("capacity_mw")


def daily_fuel() -> pd.DataFrame:
    """Daily closes: gas_ttf (€/MWh), co2 (€/t); index = local trading date (naive midnight)."""
    w = wide({"gas_ttf": "fuel.gas_ttf", "co2": "fuel.co2"})
    w.index = pd.DatetimeIndex(w.index.tz_convert(TZ).tz_localize(None))
    return w


def _weather_columns(dataset: str, have) -> list[str]:
    """Full column grid (point-major, then variable, then lead) so points without data keep all-NaN columns;
    columns in silver but not in the grid (point set changed) are kept at the end."""
    from pipeline.lake.ingest import openmeteo
    spec = openmeteo.DATASETS[dataset]
    try:
        pts = openmeteo.points(spec["set"])["name"]
    except FileNotFoundError:
        return list(have)
    grid = [f"{v}_previous_day{k}|{p}" for p in pts for v in spec["vars"] for k in (1, 2)]
    return grid + [c for c in have if c not in set(grid)]


def weather(dataset: str) -> pd.DataFrame:
    """Open-Meteo previous-runs archive of one point dataset (solar_points | solar_grid_points |
    wind_onshore_points | wind_offshore_points): hourly, UTC, columns '<var>_previous_day<N>|<point>'."""
    table = WEATHER_TABLE[dataset]                                       # KeyError for unknown datasets
    t = store.read_table(table)
    if t.empty:
        raise LookupError(f"silver table '{table}' is empty (run python -m pipeline.lake.ingest.run)")
    t = t.sort_values("known_at", kind="stable").drop_duplicates(["series_id", "valid_time"], keep="last")
    m = t.series_id.str.extract(_WX)
    t = t.assign(col=m["var"] + "_previous_day" + m["n"] + "|" + m["point"])
    w = t.pivot(index="valid_time", columns="col", values="value").sort_index()
    w.index.name = None; w.columns.name = None
    return w.reindex(columns=_weather_columns(dataset, w.columns))


def outages(zone: str) -> pd.DataFrame:
    """Every stored revision of the unavailability messages of a zone (no dedupe), legacy column names."""
    t = store.read_table("outages", filters=[("zone", "=", zone)])
    if t.empty:
        raise LookupError(f"no outage messages for zone '{zone}' in silver")
    return t[list(OUTAGE_COLUMNS)].rename(columns=OUTAGE_COLUMNS).reset_index(drop=True)


def reference(name: str) -> pd.DataFrame:
    """Latest reference snapshot (silver/reference/<name>/)."""
    return _reference.load(name)
