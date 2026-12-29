"""
ENTSO-E Transparency Platform data for DE_LU (what the Arena scores against):
  load_entsoe()      actual total load, quarter-hourly MW   → data/long/load_entsoe.csv
  load_forecast()    TSO day-ahead load forecast, MW        → data/long/load_forecast_entsoe.csv
Token: ENTSOE_API_KEY in energy-arena-participate/.env (never printed).
"""
from __future__ import annotations
from datetime import date, datetime
from pathlib import Path
import time
import pandas as pd
from . import history

ENV = history.data.ROOT / "energy-arena-participate" / ".env"
START_YEAR = history.START_YEAR
FIRST_DAY = pd.Timestamp("2018-10-01", tz="Europe/Berlin")      # DE_LU bidding zone starts here


def _client():
    from entsoe import EntsoePandasClient
    key = next((l.split("=", 1)[1].strip().strip("\"'") for l in ENV.read_text().splitlines()
                if l.startswith("ENTSOE_API_KEY=")), "")
    if not key:
        raise RuntimeError("ENTSOE_API_KEY missing in .env")
    return EntsoePandasClient(api_key=key)


def _fetch(fn, name, y, lo=None, hi=None):
    start = max(pd.Timestamp(f"{y}-01-01", tz="Europe/Berlin"), FIRST_DAY) if lo is None else lo
    end = min(pd.Timestamp(f"{y + 1}-01-01", tz="Europe/Berlin"), pd.Timestamp.now(tz="Europe/Berlin").floor("D") + pd.Timedelta(days=2)) if hi is None else hi
    for attempt in range(3):
        try:
            s = fn(start, end); break
        except Exception as e:            # network hiccup / rate limit
            print(f"  retry {y}: {str(e)[:80]}"); time.sleep(5)
    else:
        raise RuntimeError(f"ENTSO-E {name} {y} failed")
    s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
    s.index = s.index.tz_convert("UTC"); print(f"  ENTSO-E {name} {y}: {len(s):,} values"); return s.astype(float)


def _year_loop(fn, name: str, refresh: bool) -> pd.Series:
    """Cached; backfills years before the cache start, refreshes the current year."""
    p = history.OUT / f"{name}.csv"
    old = None
    if p.exists():
        old = pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0]; old.index = pd.to_datetime(old.index, utc=True)
    parts = [] if old is None else [old]
    if old is None:
        parts += [_fetch(fn, name, y) for y in range(START_YEAR, date.today().year + 1)]
    else:
        if old.index.min() > FIRST_DAY.tz_convert("UTC") + pd.Timedelta(days=3):       # backfill the early history
            parts.append(_fetch(fn, name, START_YEAR, lo=FIRST_DAY, hi=old.index.min().tz_convert("Europe/Berlin")))
        if refresh:
            parts.append(_fetch(fn, name, date.today().year))
    out = pd.concat(parts).sort_index(); out = out[~out.index.duplicated(keep="last")]
    history.OUT.mkdir(parents=True, exist_ok=True); history._atomic_csv(out.rename(name), p)
    return out


def load_entsoe(refresh: bool = True) -> pd.Series:
    c = _client(); return _year_loop(lambda a, b: c.query_load("DE_LU", start=a, end=b), "load_entsoe", refresh)


def load_forecast(refresh: bool = True) -> pd.Series:
    c = _client(); return _year_loop(lambda a, b: c.query_load_forecast("DE_LU", start=a, end=b), "load_forecast_entsoe", refresh)


# ── solar ────────────────────────────────────────────────────────────────────────────────────────────────
SOLAR_FIRST = pd.Timestamp("2023-12-01", tz="Europe/Berlin")     # weather archive starts 2024-02 → enough history


def _monthly(fn, name: str, refresh: bool) -> pd.Series:
    """Download in 14-day chunks (long generation queries fail), saved after every chunk → resumable.
    refresh=False: return the cache if it exists (no network). refresh=True: resume from the last cached chunk
    and re-fetch the last 2 months (provisional values get revised)."""
    p = history.OUT / f"{name}.csv"
    old = None
    if p.exists():
        old = pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0]; old.index = pd.to_datetime(old.index, utc=True)
    if old is not None and not refresh:
        return old                                        # cache only, no network
    now = pd.Timestamp.now(tz="Europe/Berlin").floor("D") + pd.Timedelta(days=2)
    if old is None:
        start = SOLAR_FIRST
    else:                                                 # resume + re-fetch the provisional last 2 months
        start = min(old.index.max().tz_convert("Europe/Berlin").floor("D"), (now - pd.DateOffset(months=2)).floor("D"))
    out = old
    while start < now - pd.Timedelta(days=1):
        end = min(start + pd.Timedelta(days=14), now)
        for attempt in range(4):
            try:
                s = fn(start, end); break
            except Exception as e:
                print(f"  retry {name} {start:%Y-%m-%d}: {str(e)[:60]}", flush=True); time.sleep(10)
        else:
            raise RuntimeError(f"ENTSO-E {name} {start:%Y-%m-%d} failed")
        s.index = s.index.tz_convert("UTC"); s = s.astype(float)
        out = s if out is None else pd.concat([out, s]); out = out[~out.index.duplicated(keep="last")].sort_index()
        history.OUT.mkdir(parents=True, exist_ok=True); history._atomic_csv(out.rename(name), p)
        print(f"  ENTSO-E {name} {start:%Y-%m-%d}: {len(s):,}", flush=True); start = end
    return out


def solar_entsoe(refresh: bool = True) -> pd.Series:
    """Actual solar generation, MW, 15 min (ENTSO-E 16.1.B&C = the Arena's ground truth for challenge 4)."""
    c = _client()

    def get(a, b):
        g = c.query_generation("DE_LU", start=a, end=b, psr_type="B16")
        if isinstance(g.columns, pd.MultiIndex):          # (Solar, Actual Aggregated | Actual Consumption)
            return g[("Solar", "Actual Aggregated")]
        return g["Solar"] if "Solar" in g else g.iloc[:, 0]
    return _monthly(get, "solar_entsoe", refresh)


def solar_forecast_entsoe(refresh: bool = True) -> pd.Series:
    """TSOs' own day-ahead solar forecast, MW, 15 min (published before the D−1 18:00 deadline)."""
    c = _client()
    return _monthly(lambda a, b: c.query_wind_and_solar_forecast("DE_LU", start=a, end=b, psr_type="B16")["Solar"],
                    "solar_forecast_entsoe", refresh)


def solar_capacity() -> pd.Series:
    """Installed solar capacity [MW] as declared at the start of each year (ENTSO-E 14.1.A), index = year."""
    p = history.OUT / "solar_capacity_entsoe.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0).iloc[:, 0]
    c = _client(); out = {}
    for y in range(START_YEAR, date.today().year + 1):
        k = c.query_installed_generation_capacity("DE_LU", start=pd.Timestamp(f"{y}-01-01", tz="Europe/Berlin"),
                                                  end=pd.Timestamp(f"{y}-12-31", tz="Europe/Berlin"), psr_type="B16")
        out[y] = float(k["Solar"].iloc[0])
    s = pd.Series(out, name="capacity_mw"); s.to_csv(p); return s


# ── wind (onshore B19 / offshore B18) ────────────────────────────────────────────────────────────────────
WIND_PSR = {"onshore": "B19", "offshore": "B18"}
WIND_COL = {"onshore": "Wind Onshore", "offshore": "Wind Offshore"}


def wind_forecast_entsoe(kind: str, refresh: bool = True) -> pd.Series:
    """TSOs' day-ahead wind forecast (ENTSO-E 14.1.D), MW, 15 min. kind = 'onshore' | 'offshore'."""
    c = _client(); col = WIND_COL[kind]

    def get(a, b):
        g = c.query_wind_and_solar_forecast("DE_LU", start=a, end=b, psr_type=WIND_PSR[kind])
        if isinstance(g, pd.DataFrame):
            return g[col] if col in g else g.iloc[:, 0]
        return g
    return _monthly(get, f"wind_{kind}_forecast_entsoe", refresh)


def wind_capacity(kind: str) -> pd.Series:
    """Installed wind capacity [MW] declared at the start of each year (ENTSO-E 14.1.A), index = year."""
    p = history.OUT / f"wind_{kind}_capacity_entsoe.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0).iloc[:, 0]
    c = _client(); out = {}
    for y in range(START_YEAR, date.today().year + 1):
        k = c.query_installed_generation_capacity("DE_LU", start=pd.Timestamp(f"{y}-01-01", tz="Europe/Berlin"),
                                                  end=pd.Timestamp(f"{y}-12-31", tz="Europe/Berlin"), psr_type=WIND_PSR[kind])
        out[y] = float(k[WIND_COL[kind]].iloc[0] if WIND_COL[kind] in k else k.iloc[0, 0])
    s = pd.Series(out, name="capacity_mw"); s.to_csv(p); return s


if __name__ == "__main__":
    E = load_entsoe(); Fc = load_forecast(); S = history.load_smard_long(refresh=False)
    d = pd.DataFrame({"entsoe": E, "smard": S, "tso_forecast": Fc}).dropna(subset=["entsoe", "smard"])
    d["diff"] = d.smard - d.entsoe
    print(f"\noverlap {len(d):,} quarter-hours  ({d.index.min().date()} → {d.index.max().date()})")
    print("SMARD − ENTSO-E by year [MW]:"); print(d.groupby(d.index.year)["diff"].agg(["mean", "std", "min", "max"]).round(0))
    print("RMSE(SMARD vs ENTSO-E):", round(float((d["diff"] ** 2).mean() ** .5)), "MW;  relative:", round(float((d["diff"].abs() / d.entsoe).mean()) * 100, 2), "%")
    e = d.dropna(subset=["tso_forecast"]); print("TSO day-ahead forecast RMSE vs ENTSO-E actual:", round(float(((e.tso_forecast - e.entsoe) ** 2).mean() ** .5)), "MW")
