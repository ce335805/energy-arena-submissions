"""Open-Meteo weather. Raw frames keep one column per (variable, point), exactly as the legacy parquets:
'<var>_previous_day{1,2}|<point>' for the previous-runs API, '<var>|<point>' for the historical-forecast API.
Points come from reference snapshots silver/reference/weather_points_<set> (name, lat, lon[, weight])."""
from __future__ import annotations
import time
from datetime import date

import numpy as np
import pandas as pd
import requests

from .. import env, reference

PREV_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"
HISTORICAL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

SOLAR_VARS = ["shortwave_radiation", "diffuse_radiation", "cloud_cover", "temperature_2m", "snowfall"]
GRID_VARS = ["shortwave_radiation", "diffuse_radiation", "temperature_2m", "wind_speed_10m"]
WIND_VARS = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m"]

DATASETS = {
    "temp_long":            {"window": (3, 2), "set": "temp", "vars": ["temperature_2m"], "api": "historical"},
    "temp_dayahead":        {"window": (3, 2), "set": "temp", "vars": ["temperature_2m"], "api": "prev"},
    "solar_points":         {"window": (3, 2), "set": "solar", "vars": SOLAR_VARS, "api": "prev"},
    "solar_grid_points":    {"window": (3, 2), "set": "solar_grid", "vars": GRID_VARS, "api": "prev"},
    "wind_onshore_points":  {"window": (3, 2), "set": "onshore", "vars": WIND_VARS, "api": "prev"},
    "wind_offshore_points": {"window": (3, 2), "set": "offshore", "vars": WIND_VARS, "api": "prev"},
}


def points(point_set: str) -> pd.DataFrame:
    return reference.load(f"weather_points_{point_set}")


def fetch(dataset: str, start: date, end: date, pts: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    spec = DATASETS[dataset]
    pts = points(spec["set"]) if pts is None else pts
    hourly = [f"{v}_previous_day{k}" for v in spec["vars"] for k in (1, 2)] if spec["api"] == "prev" else spec["vars"]
    params = {"latitude": ",".join(map(str, pts["lat"])), "longitude": ",".join(map(str, pts["lon"])),
              "hourly": ",".join(hourly), "start_date": start.isoformat(), "end_date": end.isoformat(),
              "timezone": "UTC", "wind_speed_unit": "ms"}
    url = PREV_RUNS if spec["api"] == "prev" else HISTORICAL
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, timeout=(10, 300), headers={"User-Agent": env.USER_AGENT})
            if r.status_code == 429:
                time.sleep(65); continue
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(20)
    res = r.json()
    res = res if isinstance(res, list) else [res]
    t = pd.to_datetime(res[0]["hourly"]["time"], utc=True)
    cols = {f"{v}|{p}": np.array(c["hourly"][v], dtype=float) for p, c in zip(pts["name"], res) for v in hourly}
    return pd.DataFrame(cols, index=t), {"url": url, "params": params}
