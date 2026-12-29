"""
Load DE_LU total load from SMARD and reshape it into a day × quarter-hour matrix.

Representation used by all models:

    Y : DataFrame, index = local calendar day (Europe/Berlin), columns = slot 0..95
    Y.loc[D, k] = load in MW during [D 00:00 + k·15min, +15min) local time

DST days (92 / 100 quarter-hours) don't fit a 96-column matrix, so they are set
to NaN (2 days per year). The daily index is gap-free, so a lag of d days is
just a row shift: Y.shift(d).
"""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]  # energy-machiene-learning/
REPO = ROOT / "energy-arena-participate"
sys.path.insert(0, str(REPO))

from _starter_core import SMARD_DOWNLOAD_URL, _parse_smard_csv_points  # noqa: E402

TZ = "Europe/Berlin"
CACHE = ROOT / "data" / "smard_load_de_lu.csv"
FIRST_YEAR = 2023

# SMARD "Netzlast" (total load), DE-LU, quarter-hourly. Values come as MWh per
# 15 min, ×4 converts to average MW (same constants the Arena gives the starter).
SMARD_MODULE_ID = 5000410
SMARD_REGION = "DE-LU"
MWH_PER_QH_TO_MW = 4.0


def _download(start: datetime, end: datetime) -> pd.Series:
    body = {"request_form": [{
        "format": "CSV", "moduleIds": [SMARD_MODULE_ID], "region": SMARD_REGION,
        "timestamp_from": int(start.timestamp() * 1000),
        "timestamp_to": int(end.timestamp() * 1000),
        "type": "discrete", "language": "en", "resolution": "quarterhour",
    }]}
    r = requests.post(SMARD_DOWNLOAD_URL, json=body, timeout=120)
    r.raise_for_status()
    pts = _parse_smard_csv_points(r.content, timezone_name=TZ, value_multiplier=MWH_PER_QH_TO_MW)
    return pd.Series([p["value"] for p in pts],
                     index=pd.DatetimeIndex([p["ts"] for p in pts]), dtype=float)


def load_series(refresh: bool = True) -> pd.Series:
    """Quarter-hourly load in MW, UTC index. Cached in data/; refreshes the current year."""
    tz = ZoneInfo(TZ)
    now = datetime.now(tz)
    cached = None
    if CACHE.exists():
        cached = pd.read_csv(CACHE, index_col=0, parse_dates=True)["load_mw"]
        cached.index = pd.to_datetime(cached.index, utc=True)

    years = range(FIRST_YEAR, now.year + 1) if cached is None else ([now.year] if refresh else [])
    parts = [] if cached is None else [cached]
    for year in years:
        start = datetime(year, 1, 1, tzinfo=tz)
        end = min(datetime(year + 1, 1, 1, tzinfo=tz), now)
        print(f"  downloading SMARD load {year} ...")
        parts.append(_download(start, end))

    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    CACHE.parent.mkdir(exist_ok=True)
    s.rename("load_mw").to_csv(CACHE)
    return s


def to_daily_matrix(s: pd.Series) -> pd.DataFrame:
    """
    Series (UTC) -> Y[day, slot] with 96 local wall-clock slots.

    DST days are mapped onto the 96-slot grid so lags never hit a hole:
      autumn (100 values): the doubled 02:00–02:45 hour is averaged
      spring  (92 values): the missing 02:00–02:45 hour is linearly interpolated
    Days with fewer than 92 values (data gaps, today's partial day) stay NaN.
    """
    local = s.tz_convert(TZ)
    df = pd.DataFrame({
        "day": local.index.date,
        "slot": local.index.hour * 4 + local.index.minute // 15,
        "v": local.values,
    })
    counts = df.groupby("day").size()
    ok_days = counts[counts >= 92].index
    Y = df[df.day.isin(ok_days)].groupby(["day", "slot"]).v.mean().unstack("slot")
    Y = Y.reindex(columns=range(96)).interpolate(axis=1, limit=4, limit_area="inside")
    Y.loc[Y.isna().any(axis=1)] = np.nan
    all_days = pd.date_range(min(df.day), max(df.day), freq="D").date
    return Y.reindex(all_days)


def slot_timestamps(day: date) -> pd.DatetimeIndex:
    """Local timestamps of the 96 slots of a (non-DST) day."""
    return pd.date_range(pd.Timestamp(day, tz=TZ), periods=96, freq="15min")
