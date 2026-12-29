"""
ENTSO-E Transparency Platform data for DE_LU (what the Arena scores against), from the data lake (silver, latest
values; ingest: pipeline/lake/ingest/entsoe.py):
  load_entsoe()                 actual total load, quarter-hourly MW
  load_forecast()               TSO day-ahead load forecast, MW              (benchmark only)
  solar_entsoe()                actual solar generation (16.1.B&C, the Arena's truth for challenge 4)
  solar_forecast_entsoe()       TSO day-ahead solar forecast                 (benchmark only)
  solar_capacity(), wind_capacity(kind)    installed capacity per year (14.1.A), index = year
  wind_forecast_entsoe(kind)    TSO day-ahead wind forecast (14.1.D)         (benchmark only)
TSO forecasts are read with purpose="benchmark": they are comparisons, never live model inputs.
`refresh` is accepted for compatibility and ignored.
"""
from __future__ import annotations
import pandas as pd
from . import history, lakeio

ENV = history.lakeio._ROOT / "energy-arena-participate" / ".env"
START_YEAR = history.START_YEAR
FIRST_DAY = pd.Timestamp("2018-10-01", tz="Europe/Berlin")      # DE_LU bidding zone starts here
SOLAR_FIRST = pd.Timestamp("2023-12-01", tz="Europe/Berlin")
WIND_PSR = {"onshore": "B19", "offshore": "B18"}


def _client():
    """ENTSO-E API client (only the live forecasters still use it; removed with their download code)."""
    from entsoe import EntsoePandasClient
    key = next((l.split("=", 1)[1].strip().strip("\"'") for l in ENV.read_text().splitlines()
                if l.startswith("ENTSOE_API_KEY=")), "")
    if not key:
        raise RuntimeError("ENTSOE_API_KEY missing in .env")
    return EntsoePandasClient(api_key=key)


def load_entsoe(refresh: bool = True) -> pd.Series:
    return lakeio.series("load.actual.entsoe").rename("load_entsoe")


def load_forecast(refresh: bool = True) -> pd.Series:
    return lakeio.series("load.forecast.tso", purpose="benchmark").rename("load_forecast_entsoe")


def solar_entsoe(refresh: bool = True) -> pd.Series:
    """Actual solar generation, MW, 15 min (ENTSO-E 16.1.B&C = the Arena's ground truth for challenge 4)."""
    return lakeio.series("solar.actual.entsoe").rename("solar_entsoe")


def solar_forecast_entsoe(refresh: bool = True) -> pd.Series:
    """TSOs' own day-ahead solar forecast, MW, 15 min (published before the D−1 18:00 deadline)."""
    return lakeio.series("solar.forecast.tso", purpose="benchmark").rename("solar_forecast_entsoe")


def solar_capacity() -> pd.Series:
    """Installed solar capacity [MW] as declared at the start of each year (ENTSO-E 14.1.A), index = year."""
    return lakeio.capacity("solar.capacity.entsoe")


def wind_forecast_entsoe(kind: str, refresh: bool = True) -> pd.Series:
    """TSOs' day-ahead wind forecast (ENTSO-E 14.1.D), MW, 15 min. kind = 'onshore' | 'offshore'."""
    return lakeio.series(f"wind_{kind}.forecast.tso", purpose="benchmark").rename(f"wind_{kind}_forecast_entsoe")


def wind_capacity(kind: str) -> pd.Series:
    """Installed wind capacity [MW] declared at the start of each year (ENTSO-E 14.1.A), index = year."""
    return lakeio.capacity(f"wind_{kind}.capacity.entsoe")


if __name__ == "__main__":
    E = load_entsoe(); Fc = load_forecast(); S = history.load_smard_long()
    d = pd.DataFrame({"entsoe": E, "smard": S, "tso_forecast": Fc}).dropna(subset=["entsoe", "smard"])
    d["diff"] = d.smard - d.entsoe
    print(f"\noverlap {len(d):,} quarter-hours  ({d.index.min().date()} → {d.index.max().date()})")
    print("SMARD − ENTSO-E by year [MW]:"); print(d.groupby(d.index.year)["diff"].agg(["mean", "std", "min", "max"]).round(0))
    print("RMSE(SMARD vs ENTSO-E):", round(float((d["diff"] ** 2).mean() ** .5)), "MW;  relative:", round(float((d["diff"].abs() / d.entsoe).mean()) * 100, 2), "%")
    e = d.dropna(subset=["tso_forecast"]); print("TSO day-ahead forecast RMSE vs ENTSO-E actual:", round(float(((e.tso_forecast - e.entsoe) ** 2).mean() ** .5)), "MW")
