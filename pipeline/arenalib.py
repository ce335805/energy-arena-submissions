"""
Shared plumbing for the live forecasters.

- puts research/ on sys.path, so forecasters reuse the research feature/model code (no copies → no
  training–serving skew)
- no downloads: every input comes from the data lake (pipeline.lake.ingest is the only fetcher)
"""
from __future__ import annotations
import importlib.util, subprocess, sys, time
from datetime import date, datetime
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent
ROOT = PIPELINE.parent
RESEARCH = ROOT / "research"
ARTIFACTS = PIPELINE / "artifacts"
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
    wind 09+RL and price 05. If D is missing in silver, run the load forecaster first (computes + saves the base)."""
    from shared import own_load
    if own_load.has_day(D):
        return
    log(f"  own load forecast for {D} missing → forecasters/load.py first")
    r = subprocess.run([sys.executable, str(PIPELINE / "forecasters" / "load.py"), D.isoformat()])
    if r.returncode or not own_load.has_day(D):
        raise RuntimeError(f"own load forecast for {D} could not be produced")
