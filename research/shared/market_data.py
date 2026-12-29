"""
Market covariates for the day-ahead price models (research/price), all cached in data/long/:

  fuel()               daily closes: TTF gas front month (Yahoo 'TTF=F', €/MWh) and CO₂ (Yahoo 'CO2.L' =
                       WisdomTree Carbon ETC, tracks EUA futures, €/t)          → fuel_yahoo.csv
  neighbour_prices()   day-ahead prices (Energy-Charts API) of the coupled neighbours, €/MWh, hourly means → da_price_neighbours.csv
  outages(zone)        ENTSO-E unavailability of generation units (REMIT, 15.1.A–D), every message version with
                       its publication time                                    → outages/<zone>_<yyyymm>.parquet

Leakage rules are applied in research/price/common.py (what is known at the 12:00 D−1 auction deadline).
Usage: python -m shared.market_data fuel | neighbours | outages DE_LU FR
"""
from __future__ import annotations
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "long"
START = pd.Timestamp("2024-02-01", tz="Europe/Berlin")
NEIGHBOURS = ["FR", "NL", "BE", "AT", "CH", "CZ", "PL", "DK_1", "NO_2"]
YAHOO = {"gas_ttf": "TTF=F", "co2": "CO2.L"}


def fuel(refresh: bool = False) -> pd.DataFrame:
    p = OUT / "fuel_yahoo.csv"
    if p.exists() and not refresh:
        return pd.read_csv(p, index_col=0, parse_dates=True)
    cols = {}
    for name, tick in YAHOO.items():
        req = urllib.request.Request(f"https://query1.finance.yahoo.com/v8/finance/chart/{tick}?range=10y&interval=1d",
                                     headers={"User-Agent": "Mozilla/5.0"})
        r = json.load(urllib.request.urlopen(req, timeout=60))["chart"]["result"][0]
        s = pd.Series(r["indicators"]["quote"][0]["close"], index=pd.to_datetime(r["timestamp"], unit="s", utc=True))
        s = s.dropna(); s.index = s.index.tz_convert("Europe/Berlin").normalize().tz_localize(None)   # trading date
        cols[name] = s[~s.index.duplicated(keep="last")]
    df = pd.DataFrame(cols).sort_index(); OUT.mkdir(parents=True, exist_ok=True); df.to_csv(p)
    print(f"fuel: {len(df)} trading days {df.index.min().date()} → {df.index.max().date()}"); return df


def _client():
    from shared import entsoe_data
    return entsoe_data._client()


def _retry(fn, what, n=4):
    for a in range(n):
        try:
            return fn()
        except Exception as e:
            if "No matching data" in str(e) or type(e).__name__ == "NoMatchingDataError":
                return None
            print(f"  retry {what}: {str(e)[:80]}", flush=True); time.sleep(10 * (a + 1))
    raise RuntimeError(f"ENTSO-E {what} failed")


def neighbour_prices(refresh: bool = False) -> pd.DataFrame:
    """Neighbour day-ahead prices from the Fraunhofer ISE Energy-Charts API (CC BY 4.0, data from ENTSO-E/SMARD;
    the ENTSO-E API was overloaded at download time). Hourly means, UTC index."""
    p = OUT / "da_price_neighbours.csv"
    if p.exists() and not refresh:
        d = pd.read_csv(p, index_col=0); d.index = pd.to_datetime(d.index, utc=True); return d
    end = pd.Timestamp.now(tz="Europe/Berlin").normalize() + pd.Timedelta(days=2); cols = {}
    for z in NEIGHBOURS:
        parts, s = [], START
        while s < end:
            e = end; url = (f"https://api.energy-charts.info/price?bzn={z.replace('_', '')}"
                                                          f"&start={s:%Y-%m-%d}&end={e:%Y-%m-%d}")
            for a in range(8):
                try:
                    r = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60)); break
                except Exception as ex:
                    time.sleep(60 * (a + 1))
            else:
                raise RuntimeError(f"energy-charts {z} {s:%Y-%m}: {ex}")
            parts.append(pd.Series(r["price"], index=pd.to_datetime(r["unix_seconds"], unit="s", utc=True), dtype=float))
            s = e; time.sleep(45)
        x = pd.concat(parts); x = x[~x.index.duplicated()].sort_index()
        cols[z] = x.resample("1h").mean(); print(f"  {z}: {len(cols[z])} hours", flush=True)
    d = pd.DataFrame(cols); d.to_csv(p); return d


def _outage_month(zone: str, m0: pd.Timestamp) -> None:
    p = OUT / "outages" / f"{zone}_{m0:%Y%m}.parquet"
    if p.exists():
        return
    m1 = m0 + pd.DateOffset(months=1); c = _client(); t0 = time.time()
    d = _retry(lambda: c.query_unavailability_of_generation_units(zone, start=m0, end=m1), f"outages {zone} {m0:%Y-%m}")
    if d is None:
        d = pd.DataFrame()
    else:
        d = d.reset_index().rename(columns={"index": "created"})
        if "created_doc_time" in d: d = d.rename(columns={"created_doc_time": "created"})
        keep = ["created", "mrid", "revision", "docstatus", "businesstype", "plant_type", "production_resource_id",
                "production_resource_name", "nominal_power", "avail_qty", "start", "end"]
        d = d[[k for k in keep if k in d]]
        for k in ["created", "start", "end"]:
            d[k] = pd.to_datetime(d[k], utc=True)
        d["nominal_power"] = pd.to_numeric(d.nominal_power, errors="coerce")
        d["avail_qty"] = pd.to_numeric(d.avail_qty, errors="coerce")
        d["revision"] = pd.to_numeric(d.revision, errors="coerce")
        d = d.astype({k: str for k in ["mrid", "docstatus", "businesstype", "plant_type", "production_resource_id",
                                       "production_resource_name"] if k in d})
    p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp"); d.to_parquet(tmp); tmp.rename(p)
    print(f"  outages {zone} {m0:%Y-%m}: {len(d):,} rows ({time.time() - t0:.0f} s)", flush=True)


def download_outages(zones=("DE_LU", "FR"), workers: int = 6) -> None:
    months = pd.date_range(START, pd.Timestamp.now(tz="Europe/Berlin") + pd.DateOffset(months=1), freq="MS")
    jobs = [(z, m) for m in months for z in zones]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _outage_month(*j), jobs))


def outages(zone: str) -> pd.DataFrame:
    fs = sorted((OUT / "outages").glob(f"{zone}_*.parquet"))
    d = pd.concat([pd.read_parquet(f) for f in fs if f.stat().st_size > 0], ignore_index=True)
    return d.drop_duplicates(["mrid", "revision", "start", "end", "avail_qty"])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    what = sys.argv[1]
    if what == "fuel": print(fuel(refresh=True).tail())
    elif what == "neighbours": print(neighbour_prices(refresh=True).tail())
    elif what == "outages": download_outages(tuple(sys.argv[2:]) or ("DE_LU", "FR"))
