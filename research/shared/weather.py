"""
German "average" temperature from Open-Meteo (free, no key), on the same
day × 96-slot grid as the load matrix Y.

T_DE(t) = Σ_c p_c · T_c(t) / Σ_c p_c   — population-weighted mean over 8 big cities
(load happens where people and industry are, so weight by population).

Source: historical-forecast-api.open-meteo.com — stitched from the first hours of
past weather-model runs, i.e. very close to the *observed* temperature. Using it
for the target day D therefore assumes a perfect temperature forecast (an
"oracle"). Real day-ahead temperature forecasts are off by ~1–2 °C.
"""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import requests

from .data import FIRST_YEAR, ROOT

CACHE = ROOT / "data" / "temperature_de.csv"
URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

CITIES = {  # name: (lat, lon, population in millions)
    "Berlin": (52.52, 13.40, 3.8), "Hamburg": (53.55, 9.99, 1.9),
    "Munich": (48.14, 11.58, 1.5), "Cologne": (50.94, 6.96, 1.1),
    "Frankfurt": (50.11, 8.68, 0.8), "Stuttgart": (48.78, 9.18, 0.6),
    "Leipzig": (51.34, 12.37, 0.6), "Hanover": (52.37, 9.73, 0.5),
}


def _download(start: date, end: date) -> pd.Series:
    lats = ",".join(str(v[0]) for v in CITIES.values())
    lons = ",".join(str(v[1]) for v in CITIES.values())
    r = requests.get(URL, params={
        "latitude": lats, "longitude": lons, "hourly": "temperature_2m",
        "start_date": start.isoformat(), "end_date": end.isoformat(), "timezone": "UTC",
    }, timeout=120)
    r.raise_for_status()
    per_city = r.json()
    weights = np.array([v[2] for v in CITIES.values()])
    temps = np.array([c["hourly"]["temperature_2m"] for c in per_city], dtype=float)  # (cities, hours)
    t = pd.to_datetime(per_city[0]["hourly"]["time"], utc=True)
    return pd.Series(weights @ temps / weights.sum(), index=t)


def load_temperature(refresh: bool = True) -> pd.Series:
    """Hourly population-weighted temperature (°C), UTC index, through tomorrow. Cached."""
    today = datetime.now().date()
    end = date.fromordinal(today.toordinal() + 2)
    if CACHE.exists() and not refresh:
        s = pd.read_csv(CACHE, index_col=0, parse_dates=True).iloc[:, 0]
        s.index = pd.to_datetime(s.index, utc=True)
        return s
    parts = []
    for year in range(FIRST_YEAR, today.year + 1):
        print(f"  downloading temperature {year} ...")
        parts.append(_download(date(year, 1, 1), min(date(year, 12, 31), end)))
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")].dropna()
    CACHE.parent.mkdir(exist_ok=True)
    s.rename("temp_c").to_csv(CACHE)
    return s


def to_daily_matrix_temp(s: pd.Series) -> pd.DataFrame:
    """Hourly → 15 min (linear interpolation) → T[day, slot] in local time, like Y."""
    from .data import to_daily_matrix
    # hourly stamps 00:00…23:00 → extend the last hour to :45 so the final day is complete
    s = pd.concat([s, pd.Series([s.iloc[-1]], index=[s.index[-1] + pd.Timedelta(minutes=45)])])
    qh = s.resample("15min").interpolate("linear")
    return to_daily_matrix(qh)
