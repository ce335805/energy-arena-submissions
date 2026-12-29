"""
SMARD (Bundesnetzagentur) generation series = the Arena's public ground truth for the DE_LU generation challenges.
Module ids from the Arena challenge metadata (`smard_counterpart`): values are MWh per quarter-hour, ×4 → MW.

    wind onshore  1004067   (challenge 6)      wind offshore 1001225   (challenge 64)      solar 1004068 (challenge 4)

Cached in data/long/smard_<name>.csv; refresh=True re-downloads the current and the previous year (provisional values).
"""
from __future__ import annotations
from datetime import datetime
from zoneinfo import ZoneInfo
import time
import pandas as pd, requests
from . import data, history

MODULES = {"wind_onshore": 1004067, "wind_offshore": 1001225, "solar": 1004068}
FIRST_YEAR = 2023


def _download(module: int, start: datetime, end: datetime) -> pd.Series:
    body = {"request_form": [{"format": "CSV", "moduleIds": [module], "region": "DE-LU",
                              "timestamp_from": int(start.timestamp() * 1000), "timestamp_to": int(end.timestamp() * 1000),
                              "type": "discrete", "language": "en", "resolution": "quarterhour"}]}
    for attempt in range(4):
        try:
            r = requests.post(data.SMARD_DOWNLOAD_URL, json=body, timeout=180); r.raise_for_status(); break
        except Exception as e:
            print(f"  retry SMARD {module}: {str(e)[:60]}", flush=True); time.sleep(10)
    else:
        raise RuntimeError(f"SMARD {module} failed")
    pts = data._parse_smard_csv_points(r.content, timezone_name=data.TZ, value_multiplier=4.0)
    s = pd.Series([p["value"] for p in pts], index=pd.DatetimeIndex([p["ts"] for p in pts]), dtype=float)
    s.index = s.index.tz_convert("UTC") if s.index.tz is not None else s.index.tz_localize(data.TZ).tz_convert("UTC")
    return s


def series(name: str, refresh: bool = False) -> pd.Series:
    p = history.OUT / f"smard_{name}.csv"; tz = ZoneInfo(data.TZ); now = datetime.now(tz)
    old = None
    if p.exists():
        old = pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0]; old.index = pd.to_datetime(old.index, utc=True)
        if not refresh:
            return old
    years = range(FIRST_YEAR, now.year + 1) if old is None else [now.year - 1, now.year]
    parts = [] if old is None else [old]
    for y in years:
        parts.append(_download(MODULES[name], datetime(y, 1, 1, tzinfo=tz), min(datetime(y + 1, 1, 1, tzinfo=tz), now)))
        print(f"  SMARD {name} {y}: {len(parts[-1]):,}", flush=True)
    s = pd.concat(parts).sort_index(); s = s[~s.index.duplicated(keep="last")].dropna()
    history.OUT.mkdir(parents=True, exist_ok=True); history._atomic_csv(s.rename(name), p)
    return s
