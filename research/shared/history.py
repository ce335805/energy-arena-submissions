"""
Long-history data (2018-10 → now; DE_LU zone starts 2018-10-01) for models that want "as much data as possible",
read from the data lake (silver, latest values; fill it with `python -m pipeline.lake.ingest.run`).

  load_long()          quarter-hourly load, MW — ENTSO-E (Arena's scoring source), SMARD fills gaps
  load_smard_long()    same from SMARD (identical history; only the newest ~2 days differ, provisional)
  temperature_long()   hourly population-weighted temperature (Open-Meteo)
  holidays()           DataFrame: date, name, nationwide, states (Nager.Date)
  school_holidays()    DataFrame: start, end, name, state (OpenHolidays)

`refresh` is accepted for compatibility and ignored: research never downloads, the lake ingest does.
"""
from __future__ import annotations
import pandas as pd
from . import lakeio

START_YEAR = 2018


def load_smard_long(refresh: bool = True) -> pd.Series:
    return lakeio.series("load.actual.smard").rename("load_mw")


def load_long(refresh: bool = True) -> pd.Series:
    """Observed load, MW, UTC index. ENTSO-E is primary (= what the Arena scores against); quarter-hours
    ENTSO-E lacks are filled from SMARD."""
    from . import entsoe_data
    try:
        E = entsoe_data.load_entsoe()
    except LookupError as exc:                     # no ENTSO-E load in the lake → SMARD completely
        print(f"  {exc}; using SMARD")
        return load_smard_long()
    try:
        E = E.combine_first(load_smard_long())
    except LookupError:
        pass
    return E.rename("load_mw")


def temperature_long(refresh: bool = True) -> pd.Series:
    return lakeio.series("wx.temperature_2m.pop8").rename("temp_c")


def holidays() -> pd.DataFrame:
    d = lakeio.reference("holidays")
    d["date"] = pd.to_datetime(d["date"])
    return d


def school_holidays() -> pd.DataFrame:
    d = lakeio.reference("school_holidays")
    d["start"], d["end"] = pd.to_datetime(d["start"]), pd.to_datetime(d["end"])
    return d


if __name__ == "__main__":
    L = load_long(); T = temperature_long(); H = holidays(); S = school_holidays()
    print(f"load   {L.index.min().date()} → {L.index.max().date()}  n={len(L):,}")
    print(f"temp   {T.index.min().date()} → {T.index.max().date()}  n={len(T):,}")
    print(f"public holidays n={len(H)}  ({H.date.min().date()} → {H.date.max().date()})")
    print(f"school holidays n={len(S)}  states={S.state.nunique()}")
    yr = L.groupby(L.index.year).agg(["count", "mean"]).round(0)
    print("\nload per year (count, mean MW):\n", yr)
