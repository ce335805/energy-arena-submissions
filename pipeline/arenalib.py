"""
Shared plumbing for the live forecasters.

- puts research/ on sys.path, so forecasters reuse the research feature/model code (no copies → no
  training–serving skew)
- incremental cache updates of data/long/*.csv (fetch only the last few days, merge, atomic write)
"""
from __future__ import annotations
import importlib.util, sys, time
from datetime import date, datetime, timedelta
from pathlib import Path
import pandas as pd

PIPELINE = Path(__file__).resolve().parent
ROOT = PIPELINE.parent
RESEARCH = ROOT / "research"
ARTIFACTS = PIPELINE / "artifacts"
LONG = ROOT / "data" / "long"
TZ = "Europe/Berlin"
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))


def load_module(name: str, path: Path, argv: list[str] | None = None):
    """Import a research script by path (they are not packages). argv: some scripts parse sys.argv at import."""
    old = sys.argv
    if argv is not None:
        sys.argv = argv
    try:
        s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
        sys.modules[name] = m; s.loader.exec_module(m); return m
    finally:
        sys.argv = old


def log(msg: str):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def read_series(path: Path) -> pd.Series:
    s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    s.index = pd.to_datetime(s.index, utc=True); return s


def update_series(path: Path, fetch, days_back: int = 3, until: date | None = None, retries: int = 3) -> pd.Series:
    """Append fresh data to a cached UTC series: fetch(start, end) for [last cached day − days_back, until].
    Overlapping values are replaced by the fresh ones (revisions)."""
    from shared.history import _atomic_csv
    old = read_series(path)
    if not downloads_enabled():
        return old
    start = (old.index.max().tz_convert(TZ) - pd.Timedelta(days=days_back)).normalize()
    end = pd.Timestamp(until or date.today() + timedelta(days=1), tz=TZ)
    for a in range(retries):
        try:
            new = fetch(start, end); break
        except Exception as exc:
            if a == retries - 1: raise
            log(f"  {path.name}: {str(exc)[:80]} → retry in {30 * (a + 1)} s"); time.sleep(30 * (a + 1))
    if isinstance(new, pd.DataFrame):
        new = new.iloc[:, 0]
    new.index = pd.to_datetime(new.index, utc=True)
    s = pd.concat([old, new.dropna()]).sort_index(); s = s[~s.index.duplicated(keep="last")]
    _atomic_csv(s.rename(old.name), path)
    log(f"  {path.name}: {old.index.max():%Y-%m-%d %H:%M} → {s.index.max():%Y-%m-%d %H:%M} UTC")
    return s


def downloads_enabled() -> bool:
    """False when the daily pipeline has already ingested into the lake and exported data/long
    (PIPELINE_NO_DOWNLOAD=1): forecasters then rebuild their caches from local files only."""
    import os
    return os.environ.get("PIPELINE_NO_DOWNLOAD", "") != "1"


def update_parquet(path: Path, fetch, D: date, days_back: int = 3) -> pd.DataFrame:
    """Append fresh hourly weather-forecast archive rows (Open-Meteo previous runs) up to target day D + 1.
    fetch(start_date, end_date) → DataFrame with the same columns."""
    old = pd.read_parquet(path)
    if not downloads_enabled():
        return old
    start = (old.index.max() - pd.Timedelta(days=days_back)).date()
    new = fetch(start, D + timedelta(days=1))
    missing = set(old.columns) - set(new.columns)
    if missing:
        raise RuntimeError(f"{path.name}: fresh download lacks {len(missing)} columns (point set changed?)")
    d = pd.concat([old, new[old.columns]]).sort_index(); d = d[~d.index.duplicated(keep="last")]
    tmp = path.with_suffix(".tmp.parquet"); d.to_parquet(tmp); tmp.replace(path)
    log(f"  {path.name}: {old.index.max():%Y-%m-%d %H:%M} → {d.index.max():%Y-%m-%d %H:%M} UTC")
    return d


def cli(predict):
    """Forecaster entry point:  python <forecaster>.py YYYY-MM-DD [--no_refresh] [--out file.npy] [extra args]"""
    import argparse
    import numpy as np
    ap = argparse.ArgumentParser(); ap.add_argument("day"); ap.add_argument("extra", nargs="*")
    ap.add_argument("--no_refresh", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args(); D = date.fromisoformat(a.day); t0 = time.time()
    y = np.asarray(predict(D, *a.extra, refresh=not a.no_refresh), dtype=float)
    assert y.shape == (96,) and np.isfinite(y).all(), f"bad forecast {y.shape}"
    if a.out: np.save(a.out, y)
    log(f"forecast {D} {' '.join(a.extra)}: mean {y.mean():,.1f}  min {y.min():,.1f}  max {y.max():,.1f}  "
        f"({time.time() - t0:.0f} s)")


PREPARED = ARTIFACTS / "prepared"


def mark_prepared(tag: str, D: date):
    """Stamp: data + research caches for target day D were refreshed now (avoids redoing it per challenge)."""
    PREPARED.mkdir(parents=True, exist_ok=True); (PREPARED / f"{tag}_{D}.txt").write_text(datetime.now().isoformat())


def is_prepared(tag: str, D: date, max_age_h: float = 3.0) -> bool:
    p = PREPARED / f"{tag}_{D}.txt"
    return p.exists() and (time.time() - p.stat().st_mtime) < max_age_h * 3600


def ensure_own_load(D: date):
    """Our load forecast for D (load model 16 base, shared/own_load.py) replaces the TSO load forecast as input of
    wind 09+RL and price 05. If D is missing, run the load forecaster first (computes + exports the base for D)."""
    import subprocess
    p = LONG / "load_forecast_own16.csv"
    if p.exists() and D.isoformat() in pd.read_csv(p, index_col=0).index:
        return
    log(f"  own load forecast for {D} missing → forecasters/load.py first")
    r = subprocess.run([sys.executable, str(PIPELINE / "forecasters" / "load.py"), D.isoformat()])
    if r.returncode or D.isoformat() not in pd.read_csv(p, index_col=0).index:
        raise RuntimeError(f"own load forecast for {D} could not be produced")
