"""One-off (2026-12-29): the load model 16 base forecast from data/long/load_forecast_own16.csv into silver
(forecast.load.m16_base.s00…s95). Lossless, unlike the old backfill into forecast.load.own (UTC instants), which
dropped 4 wall-clock slots on every spring-DST day. known_at = min(D−1 18:00 Berlin, file mtime), as in the backfill.
Idempotent (change-only append).

    python -m pipeline.lake.migrations.own_load_base [csv]
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

from .. import paths

if str(paths.ROOT / "research") not in sys.path:
    sys.path.insert(0, str(paths.ROOT / "research"))

CSV = paths.ROOT / "data" / "long" / "load_forecast_own16.csv"


def migrate(csv: Path = CSV) -> int:
    from shared import own_load
    M = pd.read_csv(csv, index_col=0)
    M.index = pd.DatetimeIndex(pd.to_datetime(M.index)); M.columns = range(96)
    mtime = pd.Timestamp(csv.stat().st_mtime, unit="s", tz="UTC").floor("s")
    deadline = (M.index - pd.Timedelta(days=1) + pd.Timedelta(hours=18)).tz_localize("Europe/Berlin").tz_convert("UTC")
    return own_load.save(M, deadline.where(deadline < mtime, mtime), source="legacy")


if __name__ == "__main__":
    from ...locking import lock
    with lock():
        print(f"added {migrate(Path(sys.argv[1]) if len(sys.argv) > 1 else CSV):,} values")
