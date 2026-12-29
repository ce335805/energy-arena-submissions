"""Series catalog: what each silver series is, where it lives and when its values become known."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

TZ = "Europe/Berlin"
# silver table → kind
TABLES = {
    "power": "timeseries", "benchmarks": "timeseries", "prices": "timeseries", "market": "timeseries",
    "weather_temp": "timeseries", "weather_solar": "timeseries", "weather_solar_grid": "timeseries",
    "weather_wind_onshore": "timeseries", "weather_wind_offshore": "timeseries", "own_forecasts": "timeseries",
    "outages": "events",
}


@dataclass(frozen=True)
class Series:
    id: str
    table: str
    source: str
    dataset: str
    unit: str
    resolution: str
    known: str
    model_input: bool = True
    fallback: tuple[str, ...] = field(default_factory=tuple)

    def known_at(self, valid_time: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """known_at implied by the catalog rule, for values where only the valid time is known."""
        vt = pd.DatetimeIndex(valid_time).tz_convert("UTC")
        kind, _, arg = self.known.partition(":")
        if kind == "lag":
            return vt + pd.Timedelta(arg)
        if kind == "dayahead":
            day = vt.tz_convert(TZ).normalize().tz_localize(None) - pd.Timedelta(days=1)
            return (day + pd.Timedelta(f"{arg}:00")).tz_localize(TZ, ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")
        if kind == "prevrun":
            n = int(re.search(r"\.d(\d)\.", self.id).group(1))
            return vt - pd.Timedelta(days=n) + pd.Timedelta(arg)
        raise ValueError(f"{self.id}: known_at rule '{self.known}' needs an explicit known_at from the writer")


def _make(sid: str, d: dict) -> Series:
    d = {k: v for k, v in d.items() if k in Series.__dataclass_fields__ and k != "id"}
    d["fallback"] = tuple(d.get("fallback", ()))
    return Series(id=sid, **d)


@lru_cache(maxsize=1)
def _load() -> tuple[dict[str, Series], list[tuple[re.Pattern, dict]]]:
    raw = yaml.safe_load((Path(__file__).with_name("catalog.yaml")).read_text())
    exact = {sid: _make(sid, d) for sid, d in raw["series"].items()}
    pats = [(re.compile(p.pop("regex")), p) for p in [dict(x) for x in raw.get("patterns", [])]]
    return exact, pats


def get(series_id: str) -> Series:
    exact, pats = _load()
    if series_id in exact:
        return exact[series_id]
    for rx, d in pats:
        if rx.match(series_id):
            return _make(series_id, d)
    raise KeyError(f"unknown series '{series_id}' (not in catalog.yaml)")


def all_series() -> list[Series]:
    """The explicitly listed series (pattern series are open-ended and not enumerated)."""
    return list(_load()[0].values())


def by_table(table: str) -> list[Series]:
    return [s for s in all_series() if s.table == table]


def produced_by(source: str, dataset: str) -> list[Series]:
    """Explicit series whose primary or fallback producer is source/dataset."""
    key = f"{source}/{dataset}"
    return [s for s in all_series() if f"{s.source}/{s.dataset}" == key or key in s.fallback]
