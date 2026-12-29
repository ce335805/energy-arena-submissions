"""
Live Day-Ahead Price forecast (challenge 2, deadline 12:00 D−1) = research price 05_chronos_mlp_ownload.

    ŷ_D = B_D + f_θ(x_D)
    B_D  Chronos-3-small zero-shot, hourly, 728 d context up to the end of D−1, covariates: OWN load forecast, solar,
         wind, residual load (our physics engines with the EARLY weather cutoff, day1 only ≤ 06:00), gas, CO₂,
         outages DE + FR, weekend/holiday (future) + neighbour prices (past only); spline → 15 min
    f_θ  3-seed MLP (128, α = 100) on residuals Y − B of days ≤ D−1

Steps: solar.py / wind.py "prepare" with WX_DAY1_LAST=6 (own processes) → prices, fuel, outages, neighbour prices →
research/price feature caches (until=D) → Chronos table (cached in pipeline/artifacts/price/) → MLP → predict.
"""
from __future__ import annotations
import json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["WX_DAY1_LAST"] = "6"                       # must be set before research/shared is imported
os.environ["PRICE_LOAD"] = "own"                        # own load forecast (load 16 base) instead of the TSO forecast
from datetime import date, timedelta
import numpy as np, pandas as pd
import arenalib as A

PRICE = A.RESEARCH / "price"
sys.path[:0] = [str(PRICE), str(PRICE / "methods")]
import common as C                                      # noqa: E402  (research/price)
m05 = A.load_module("m05_chronos_mlp", PRICE / "methods" / "m05_chronos_mlp.py")
m04 = m05.m04
CACHE = A.ARTIFACTS / "price"
ALPHA = float(json.loads((PRICE / "05_chronos_mlp_ownload" / "summary.json").read_text())["chosen"].split("=")[1])
HERE = Path(__file__).resolve().parent


def _prepare_generation(D: date):
    """Solar + wind physics caches with the 06:00 weather cutoff, each in its own process (module names clash)."""
    env = {**os.environ, "WX_DAY1_LAST": "6"}
    for f in ("solar.py", "wind.py"):
        tag = f"{f[:-3]}_wx6"
        if A.is_prepared(tag, D):
            continue
        A.log(f"  prepare {f[:-3]} (weather cutoff 06:00) …")
        r = subprocess.run([sys.executable, str(HERE / f), "prepare", D.isoformat()], env=env)
        if r.returncode:
            raise RuntimeError(f"{f} prepare failed")


def _energy_charts(bzn: str, start: date, end: date) -> pd.Series:
    """Day-ahead prices from the Fraunhofer ISE Energy-Charts API (same auction results as ENTSO-E/SMARD)."""
    url = f"https://api.energy-charts.info/price?bzn={bzn}&start={start}&end={end}"
    for a in range(5):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
                                                 timeout=60)); break
        except Exception as ex:
            A.log(f"  energy-charts {bzn}: {str(ex)[:60]} → retry"); time.sleep(30 * (a + 1))
    else:
        raise RuntimeError(f"energy-charts {bzn} failed")
    x = pd.Series(r["price"], index=pd.to_datetime(r["unix_seconds"], unit="s", utc=True), dtype=float)
    return x[~x.index.duplicated()].sort_index()


def _neighbours(D: date):
    from shared import market_data
    p = A.LONG / "da_price_neighbours.csv"
    old = pd.read_csv(p, index_col=0); old.index = pd.to_datetime(old.index, utc=True)
    s = (old.index.max() - pd.Timedelta(days=3)).tz_convert(A.TZ).date(); cols = {}
    for z in market_data.NEIGHBOURS:
        cols[z] = _energy_charts(z.replace("_", ""), s, D + timedelta(days=1)).resample("1h").mean(); time.sleep(3)
    new = pd.DataFrame(cols)
    d = pd.concat([old, new[old.columns]]).sort_index(); d = d[~d.index.duplicated(keep="last")]
    tmp = p.with_suffix(".tmp.csv"); d.to_csv(tmp); tmp.replace(p)
    A.log(f"  {p.name}: {old.index.max():%Y-%m-%d %H:%M} → {d.index.max():%Y-%m-%d %H:%M} UTC")


def _outages(D: date):
    """Re-download the REMIT outage month files that cover D−1 and D (latest message versions)."""
    from shared import market_data
    _retry = market_data._retry
    market_data._retry = lambda fn, what, n=2: _retry(fn, what, n)              # fail fast when ENTSO-E is down
    months = sorted({pd.Timestamp(x.year, x.month, 1, tz=A.TZ) for x in (D - timedelta(days=1), D)})
    for zone in ("DE_LU", "FR"):
        for m0 in months:
            p = A.LONG / "outages" / f"{zone}_{m0:%Y%m}.parquet"; bak = p.with_suffix(".bak")
            if p.exists(): p.replace(bak)
            try:
                market_data._outage_month(zone, m0); bak.unlink(missing_ok=True)
            except Exception as exc:                    # ENTSO-E overloaded: keep the older month file
                if bak.exists(): bak.replace(p)
                A.log(f"  WARNING outages {zone} {m0:%Y-%m} not refreshed ({str(exc)[:60]}); using cached file")


def refresh_data(D: date):
    from shared import entsoe_data, market_data
    _prepare_generation(D)
    A.ensure_own_load(D)
    c = entsoe_data._client()
    try:
        A.update_series(A.LONG / "da_price_entsoe.csv", lambda a, b: c.query_day_ahead_prices("DE_LU", start=a, end=b),
                        until=D + timedelta(days=1), retries=1)
    except Exception as exc:                            # ENTSO-E overloaded → same auction result from Energy-Charts
        A.log(f"  ENTSO-E prices failed ({str(exc)[:60]}) → Energy-Charts DE-LU")
        A.update_series(A.LONG / "da_price_entsoe.csv", lambda a, b: _energy_charts("DE-LU", a.date(), b.date()),
                        until=D + timedelta(days=1))
    if A.downloads_enabled():                           # else: the pipeline ingested + exported these already
        market_data.fuel(refresh=True)
        _outages(D)
        _neighbours(D)
    C.build(False, refresh=True, until=D); C.build(True, refresh=True, until=D)
    A.mark_prepared("price", D)


def predict(D: date, refresh: bool = True) -> np.ndarray:
    if refresh and not A.is_prepared("price", D):
        refresh_data(D)
    F = C.build(ext=True)
    days = F["days"]; Dt = pd.Timestamp(D)
    if Dt not in days:
        raise RuntimeError(f"price features do not reach {D}")
    i = days.get_loc(Dt)
    need = {k: F[k].iloc[i].values for k in ["load", "solar", "wind", "out_de", "out_fr"]}
    need |= {"price D−1": F["Y"].iloc[i - 1].values, "gas": F["gas_ttf"].iloc[[i]].values, "co2": F["co2"].iloc[[i]].values}
    bad = [k for k, v in need.items() if not np.isfinite(v).all()]
    if bad:
        raise RuntimeError(f"price inputs for {D} incomplete: {bad}")
    cfg = m04.chosen(); name = f"{cfg['model']}_{cfg['res']}_{cfg['ctx']}d_{cfg['covset']}{C.SFX}.npz"
    CACHE.mkdir(parents=True, exist_ok=True)
    if not (CACHE / name).exists():
        shutil.copy(m04.CACHE / name, CACHE / name)
    m04.CACHE = CACHE
    T = m04.table(F, cfg["model"], cfg["res"], cfg["ctx"], cfg["covset"], list(range(60, i + 1)))
    B = m04.base_matrix(F, T, cfg["res"]); X = m05.day_vector(F, B)
    ok = np.isfinite(B).all(1) & np.isfinite(X).all(1); X = np.nan_to_num(X)
    if not ok[i]:
        raise RuntimeError(f"price base/features for {D} not finite")
    m = C.train_mask(F, Dt, ok)
    A.log(f"  price 05: {m.sum()} training days up to {days[m][-1].date()}, α = {ALPHA:g}; Chronos base mean {B[i].mean():.1f}")
    f = C.mlp_fit(X[m], (F["Y"].values - B)[m], ALPHA)
    return B[i] + f(X[i])


if __name__ == "__main__":
    A.cli(predict)
