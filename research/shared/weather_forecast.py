"""
Archived DAY-AHEAD temperature forecasts (what we would really have had), from Open-Meteo's
previous-runs API: `temperature_2m_previous_dayN` = the forecast for hour t as issued ~N days earlier.

  previous_day1 ≈ forecast issued ~24 h before the target hour  (our deadline is 18:00 on D−1,
                  i.e. 6–30 h before the hours of day D → day1 is a fair proxy)
  previous_day2 ≈ 48 h lead (pessimistic)

Population-weighted over the same 8 cities as weather.py. All archives come from the data lake (silver, latest
values; ingest: pipeline/lake/ingest/openmeteo.py). `refresh` is accepted for compatibility and ignored.
Coverage: 2021 partly, 2022 → now complete; Cologne has no archive before 2024 (weights renormalised).
"""
from __future__ import annotations
from datetime import date
import numpy as np, pandas as pd
from . import lakeio
from .weather import CITIES

VARS = ["temperature_2m_previous_day1", "temperature_2m_previous_day2"]
DAYAHEAD_GRID = (pd.Timestamp("2021-01-01", tz="UTC"), "1h")      # consumers index the full hourly grid
POINT_DATASETS = {"solar": "solar_points", "solar_mastr_grid": "solar_grid_points",
                  "wind_onshore": "wind_onshore_points", "wind_offshore": "wind_offshore_points"}


def load_dayahead(refresh: bool = False) -> pd.DataFrame:
    """Columns previous_day1 / previous_day2 (°C, population-weighted), hourly UTC grid from 2021-01-01."""
    return lakeio.wide({"previous_day1": "wx.temperature_2m.d1.pop8", "previous_day2": "wx.temperature_2m.d2.pop8"},
                       grid=DAYAHEAD_GRID)


# ── solar: archived day-ahead radiation / cloud / temperature / snow forecasts at PV-weighted points ─────
# Radiation forecasts are archived from 2024-02-01 only (all models; temperature goes back to 2021).
# Points = rough split of the installed PV per federal state (MaStR, end 2024, GW) over 1–3 locations each.
PV_POINTS = {  # name: (lat, lon, GW, region)
    "BY_Munich": (48.40, 11.70, 8.0, "S"), "BY_Regensburg": (48.90, 12.30, 8.0, "S"), "BY_Franconia": (49.60, 10.60, 8.0, "S"),
    "BW_Heilbronn": (49.00, 9.30, 6.0, "S"), "BW_Freiburg": (48.20, 8.00, 4.5, "S"),
    "NW_Muenster": (51.95, 7.60, 5.5, "W"), "NW_Cologne": (50.85, 6.60, 5.0, "W"),
    "RP_Palatinate": (49.50, 7.90, 5.5, "W"), "HE_Giessen": (50.50, 9.00, 4.5, "W"),
    "NI_Hanover": (52.40, 9.70, 4.5, "N"), "NI_Emsland": (52.80, 7.80, 5.0, "N"),
    "SH_Schleswig": (54.30, 9.60, 3.0, "N"), "MV_Neubrandenburg": (53.70, 13.00, 4.0, "N"),
    "BB_Lusatia": (51.80, 14.00, 4.0, "E"), "BB_Havelland": (52.50, 12.60, 3.5, "E"),
    "SN_Leipzig": (51.20, 13.00, 4.5, "E"), "ST_Magdeburg": (52.00, 11.60, 4.5, "E"), "TH_Erfurt": (51.00, 11.00, 3.0, "E"),
}
SOLAR_VARS = ["shortwave_radiation", "diffuse_radiation", "cloud_cover", "temperature_2m", "snowfall"]
SOLAR_START = date(2024, 2, 1)
import os as _os
DAY1_LAST_HOUR = int(_os.environ.get("WX_DAY1_LAST", 14))   # price models (12:00 D−1 deadline) use 6, see research/price
#  day1 = run made 24 h before valid time t; published ~3–4 h later. It is known at the
                         # D−1 18:00 deadline only for t ≤ 14:00 local on D. Later hours of D use day2 (48 h).


def load_solar_dayahead(refresh: bool = False) -> pd.DataFrame:
    """Raw hourly archive: columns '<var>_previous_day{1,2}|<point>', UTC index."""
    return lakeio.weather("solar_points")


def wx_suffix() -> str:
    """Cache-name suffix for a non-default day1 cutoff (default 14 → '')."""
    return "" if DAY1_LAST_HOUR == 14 else f"_wx{DAY1_LAST_HOUR}"


def solar_blend(raw: pd.DataFrame) -> pd.DataFrame:
    """Leakage-safe day-ahead value per (var, point): day1 for local hours ≤ DAY1_LAST_HOUR, else day2.
    Columns '<var>|<point>'. Missing day1 values fall back to day2 (never to observations)."""
    local_h = raw.index.tz_convert("Europe/Berlin").hour
    use1 = (local_h <= DAY1_LAST_HOUR)[:, None]
    out = {}
    for v in SOLAR_VARS:
        for p in PV_POINTS:
            a, b = raw[f"{v}_previous_day1|{p}"].values, raw[f"{v}_previous_day2|{p}"].values
            out[f"{v}|{p}"] = np.where(use1[:, 0] & np.isfinite(a), a, b)
    return pd.DataFrame(out, index=raw.index)


# ── wind: archived day-ahead wind forecasts (same leakage-safe day1/day2 blend as solar) ─────────────────
# wind_speed_100m is archived from ~2024-02-20 (10 m from 2024-02-01) → wind data start 2024-03-01.
# Onshore: rough split of installed capacity per federal state (MaStR, ~2025, GW) over 1–4 locations.
# Offshore: the German wind-farm clusters (North Sea ≈ 8 GW, Baltic ≈ 1.6 GW incl. 2024/25 additions).
WIND_POINTS = {
    "onshore": {  # name: (lat, lon, GW, region)
        "NI_EastFrisia": (53.40, 7.50, 4.0, "N"), "NI_Cuxhaven": (53.55, 9.00, 3.0, "N"),
        "NI_Emsland": (52.70, 7.40, 3.0, "N"), "NI_HanoverSouth": (52.30, 10.00, 2.5, "N"),
        "SH_NorthFrisia": (54.50, 9.00, 5.0, "N"), "SH_East": (54.20, 10.50, 3.4, "N"),
        "BB_Uckermark": (53.10, 13.90, 3.5, "E"), "BB_Prignitz": (53.00, 12.00, 2.6, "E"), "BB_Lusatia": (51.80, 13.80, 2.5, "E"),
        "MV_West": (53.70, 11.80, 1.9, "E"), "MV_East": (53.90, 13.40, 2.0, "E"),
        "ST_Boerde": (52.10, 11.40, 3.0, "E"), "ST_Altmark": (52.70, 11.50, 2.5, "E"), "SN_Saxony": (51.30, 12.80, 1.4, "E"),
        "NW_Muensterland": (52.00, 7.60, 3.0, "W"), "NW_Paderborn": (51.65, 8.80, 3.0, "W"), "NW_LowerRhine": (51.40, 6.30, 1.5, "W"),
        "RP_Hunsrueck": (49.90, 7.30, 3.0, "W"), "RP_Palatinate": (49.50, 8.00, 1.0, "W"), "HE_Vogelsberg": (50.60, 9.30, 2.6, "W"),
        "TH_Thuringia": (51.10, 10.90, 1.9, "S"), "BY_Franconia": (49.80, 10.50, 2.6, "S"), "BW_Hohenlohe": (49.30, 9.70, 1.9, "S"),
    },
    "offshore": {
        "NS_Borkum": (54.05, 6.45, 2.5, "NS"), "NS_BARD_HeDreiht": (54.35, 6.05, 2.4, "NS"),
        "NS_GodeWind_Norderney": (54.00, 7.00, 1.6, "NS"), "NS_Helgoland": (54.40, 7.75, 1.0, "NS"),
        "NS_Sylt": (55.00, 7.20, 1.1, "NS"),
        "BS_Kriegers_Baltic2": (54.95, 13.10, 0.35, "BS"), "BS_Arkona_Wikinger_Eagle": (54.80, 14.00, 1.2, "BS"),
    },
}
WIND_VARS = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m"]
WIND_START = date(2024, 3, 1)


def load_wind_dayahead(kind: str, refresh: bool = False) -> pd.DataFrame:
    """Raw hourly archive for WIND_POINTS[kind]: columns '<var>_previous_day{1,2}|<point>', UTC."""
    return lakeio.weather(f"wind_{kind}_points")


def load_points_dayahead(tag: str, points: dict, vars_: list, start: date, refresh: bool = False,
                         pause_s: int = 65) -> pd.DataFrame:
    """Raw hourly archive of a point set the lake ingests (POINT_DATASETS): columns '<var>_previous_day{1,2}|<point>'.
    points / vars_ / start are kept for call compatibility (the point set lives in silver/reference). Point sets the
    lake does not ingest (e.g. the dense onshore grid) raise KeyError: add them to pipeline/lake/ingest first."""
    if tag not in POINT_DATASETS:
        raise KeyError(f"weather point set '{tag}' is not ingested into the lake (known: {sorted(POINT_DATASETS)})")
    return lakeio.weather(POINT_DATASETS[tag])


def blend(raw: pd.DataFrame, vars_: list, points) -> pd.DataFrame:
    """Leakage-safe day-ahead value per (var, point): day1 for local hours ≤ DAY1_LAST_HOUR, else day2."""
    use1 = raw.index.tz_convert("Europe/Berlin").hour <= DAY1_LAST_HOUR
    out = {}
    for v in vars_:
        for p in points:
            a, b = raw[f"{v}_previous_day1|{p}"].values, raw[f"{v}_previous_day2|{p}"].values
            out[f"{v}|{p}"] = np.where(use1 & np.isfinite(a), a, b)
    return pd.DataFrame(out, index=raw.index)


if __name__ == "__main__":
    from . import history
    F = load_dayahead(); A = history.temperature_long()
    e = (F.previous_day1 - A.reindex(F.index)).dropna()
    print(f"rows {len(F):,}, valid day1 {F.previous_day1.notna().mean():.0%}")
    print("day1 error (forecast − actual) by year [°C]:")
    print(e.groupby(e.index.year).agg(["count", "mean", "std"]).round(2))
