"""
Long-history data (2018-10 → now; DE_LU zone starts 2018-10-01) for models that want "as much data as possible".
Kept in data/long/ so models 00–04 (2023+ cache) stay reproducible.

  load_long()          quarter-hourly load, MW — ENTSO-E (Arena's scoring source), SMARD cache fills gaps
  load_smard_long()    same from SMARD (identical history; only the newest ~2 days differ, provisional)
  temperature_long()   hourly population-weighted temperature (Open-Meteo)
  holidays()           DataFrame: date, name, nationwide (Nager.Date)
  school_holidays()    DataFrame: start, end, state (OpenHolidays)
"""
from __future__ import annotations
import os
from datetime import date, datetime
from zoneinfo import ZoneInfo
import pandas as pd, requests
from . import data, weather

START_YEAR = 2018
OUT = data.ROOT / "data" / "long"


def _atomic_csv(s, p):
    """Write to a temp file, then rename: parallel readers never see a half-written CSV."""
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    s.to_csv(tmp); os.replace(tmp, p)


def _cached(name, build):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    if p.exists():
        return p
    build(p)
    return p


def load_smard_long(refresh: bool = True) -> pd.Series:
    p = OUT / "load_smard.csv"
    now = datetime.now(ZoneInfo(data.TZ)); tz = ZoneInfo(data.TZ)
    parts = []
    if p.exists():
        old = pd.read_csv(p, index_col=0, parse_dates=True)["load_mw"]
        old.index = pd.to_datetime(old.index, utc=True)
        parts, years = [old], ([now.year] if refresh else [])
    else:
        years = range(START_YEAR, now.year + 1)
    for y in years:
        print(f"  SMARD load {y} ...")
        parts.append(data._download(datetime(y, 1, 1, tzinfo=tz), min(datetime(y + 1, 1, 1, tzinfo=tz), now)))
    s = pd.concat(parts).sort_index(); s = s[~s.index.duplicated(keep="last")]
    OUT.mkdir(parents=True, exist_ok=True); _atomic_csv(s.rename("load_mw"), p)
    return s


def load_long(refresh: bool = True) -> pd.Series:
    """Observed load, MW, UTC index. ENTSO-E is primary (= what the Arena scores against); quarter-hours
    ENTSO-E lacks are filled from the SMARD cache (no new SMARD download unless ENTSO-E fails)."""
    from . import entsoe_data
    try:
        E = entsoe_data.load_entsoe(refresh=refresh)
    except Exception as exc:                       # API down / token problem → fall back to SMARD completely
        print(f"  ENTSO-E unavailable ({str(exc)[:60]}), using SMARD")
        return load_smard_long(refresh=refresh)
    sm = OUT / "load_smard.csv"
    if sm.exists():
        S = pd.read_csv(sm, index_col=0, parse_dates=True)["load_mw"]; S.index = pd.to_datetime(S.index, utc=True)
        E = E.combine_first(S)
    return E.rename("load_mw")


def temperature_long(refresh: bool = True) -> pd.Series:
    p = OUT / "temperature_long.csv"
    today = datetime.now().date(); end = date.fromordinal(today.toordinal() + 2)
    if p.exists() and not refresh:
        s = pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0]
        s.index = pd.to_datetime(s.index, utc=True); return s
    parts = []
    for y in range(START_YEAR, today.year + 1):
        print(f"  temperature {y} ...")
        parts.append(weather._download(date(y, 1, 1), end if y == today.year else date(y, 12, 31)))
    s = pd.concat(parts).sort_index(); s = s[~s.index.duplicated(keep="last")]
    OUT.mkdir(parents=True, exist_ok=True); _atomic_csv(s.rename("temp_c"), p)
    return s


def holidays() -> pd.DataFrame:
    p = OUT / "holidays.csv"
    if not p.exists():
        rows = []
        for y in range(START_YEAR, date.today().year + 2):
            r = requests.get(f"https://date.nager.at/api/v3/PublicHolidays/{y}/DE", timeout=30); r.raise_for_status()
            rows += [{"date": h["date"], "name": h["name"], "nationwide": bool(h["global"]),
                      "states": ";".join(h["counties"] or [])} for h in r.json()]
        pd.DataFrame(rows).to_csv(p, index=False)
    return pd.read_csv(p, parse_dates=["date"])


def school_holidays() -> pd.DataFrame:
    p = OUT / "school_holidays.csv"
    if not p.exists():
        rows = []
        for y in range(START_YEAR, date.today().year + 2):  # API limits the range per request
            r = requests.get("https://openholidaysapi.org/SchoolHolidays", timeout=60, params={
                "countryIsoCode": "DE", "languageIsoCode": "DE",
                "validFrom": f"{y}-01-01", "validTo": f"{y}-12-31"})
            r.raise_for_status()
            rows += [{"start": h["startDate"], "end": h["endDate"], "name": h["name"][0]["text"],
                      "state": s["code"]} for h in r.json() for s in h.get("subdivisions", [])]
        pd.DataFrame(rows).to_csv(p, index=False)
    return pd.read_csv(p, parse_dates=["start", "end"])


if __name__ == "__main__":
    L = load_long(); T = temperature_long(); H = holidays(); S = school_holidays()
    print(f"load   {L.index.min().date()} → {L.index.max().date()}  n={len(L):,}")
    print(f"temp   {T.index.min().date()} → {T.index.max().date()}  n={len(T):,}")
    print(f"public holidays n={len(H)}  ({H.date.min().date()} → {H.date.max().date()})")
    print(f"school holidays n={len(S)}  states={S.state.nunique()}")
    yr = L.groupby(L.index.year).agg(["count", "mean"]).round(0)
    print("\nload per year (count, mean MW):\n", yr)
