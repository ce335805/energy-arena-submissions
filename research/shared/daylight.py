"""
Astronomical daylight features on the day × 96-slot grid (no data download needed).

Solar elevation from the NOAA approximation (accurate to ~0.1°), at a
representative point for Germany (51°N, 10°E):

    γ   = 2π/365 · (n − 1 + (h_UTC − 12)/24)                  fractional year
    δ   = declination(γ),  E = equation of time(γ)  [min]
    ω   = (h_UTC·60 + E + 4·lon)/4 − 180                       hour angle [deg]
    sin(elev) = sin φ sin δ + cos φ cos δ cos ω

dark[D, k] = 1 if the sun is below the horizon at the slot midpoint, else 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TZ

LAT, LON = 51.0, 10.0


def solar_elevation_deg(ts_utc: pd.DatetimeIndex, lat: float = LAT, lon: float = LON) -> np.ndarray:
    n = ts_utc.dayofyear.to_numpy()
    h = ts_utc.hour.to_numpy() + ts_utc.minute.to_numpy() / 60
    g = 2 * np.pi / 365 * (n - 1 + (h - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((h * 60 + eqt + 4 * lon) / 4 - 180)
    phi = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(ha)))


def dark_matrix(days) -> pd.DataFrame:
    """dark[day, slot] ∈ {0,1} for the given local days (slot midpoints, local wall clock)."""
    rows = {}
    for d in days:
        mid = pd.date_range(pd.Timestamp(d, tz=TZ), periods=96, freq="15min") + pd.Timedelta(minutes=7.5)
        rows[d] = (solar_elevation_deg(mid.tz_convert("UTC")) < 0).astype(float)
    return pd.DataFrame.from_dict(rows, orient="index")
