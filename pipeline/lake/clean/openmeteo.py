"""Open-Meteo raw frames → silver.

Point sets: one series per (variable, lead, point): wx.<var>.d<N>.<set>.<point>.
Temperature: the 8-city population-weighted mean (as used by the load models): wx.temperature_2m[.dN].pop8;
weights are renormalised over available cities, and fewer than 6 cities → no value.

known_at = min(catalog rule, fetched_at): a live fetch is honestly known at fetch time; for a fetch long after the
fact (backfill) the rule's issue time applies (previous_dayN: valid − N days + 4 h publication delay).
"""
from __future__ import annotations
import re

import numpy as np
import pandas as pd

from .. import catalog
from ..ingest import openmeteo as ingest
from .common import timeseries

COL = re.compile(r"^(?P<var>[a-z0-9_]+?)(?:_previous_day(?P<n>\d))?\|(?P<point>.+)$")


def _known(sid: str, vt: pd.DatetimeIndex, fetched_at) -> pd.DatetimeIndex:
    rule = catalog.get(sid).known_at(vt)
    return rule.where(rule < pd.Timestamp(fetched_at), pd.Timestamp(fetched_at))


def _rows(sid, s, fetched_at, source):
    s = s.dropna()
    return timeseries(sid, s, _known(sid, s.index, fetched_at), source, fetched_at)


def _blend(raw: pd.DataFrame, prefix: str, pts: pd.DataFrame) -> pd.Series:
    w = pts.set_index("name")["weight"].astype(float)
    a = np.stack([raw[f"{prefix}|{n}"].to_numpy(dtype=float) for n in w.index])            # (cities, hours)
    ok = np.isfinite(a)
    v = (np.where(ok, a, 0) * w.to_numpy()[:, None]).sum(0) / np.maximum((ok * w.to_numpy()[:, None]).sum(0), 1e-9)
    v[ok.sum(0) < 6] = np.nan
    return pd.Series(v, index=raw.index)


def to_clean(dataset: str, raw: pd.DataFrame, meta: dict, fetched_at, pts: pd.DataFrame | None = None) -> pd.DataFrame:
    spec = ingest.DATASETS[dataset]                     # KeyError for unknown datasets
    source = meta.get("source", "openmeteo")
    if spec["set"] == "temp":
        pts = ingest.points("temp") if pts is None else pts
        if dataset == "temp_long":
            parts = [_rows("wx.temperature_2m.pop8", _blend(raw, "temperature_2m", pts), fetched_at, source)]
        else:
            parts = [_rows(f"wx.temperature_2m.d{n}.pop8", _blend(raw, f"temperature_2m_previous_day{n}", pts), fetched_at, source)
                     for n in (1, 2)]
        return pd.concat(parts, ignore_index=True)
    parts = []
    for col in raw.columns:
        m = COL.match(col)
        if not m or m["n"] is None:
            continue
        sid = f"wx.{m['var']}.d{m['n']}.{spec['set']}.{m['point']}"
        parts.append(_rows(sid, raw[col], fetched_at, source))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["series_id"])
