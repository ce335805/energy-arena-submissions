"""Reference snapshots in silver/reference/<name>/<snapshot_date>.parquet (MaStR units, holidays, weather points)."""
from __future__ import annotations
from datetime import date

import pandas as pd

from . import paths
from .store import atomic_write_parquet


def save(name: str, df: pd.DataFrame, snapshot_date: date) -> None:
    atomic_write_parquet(df.reset_index(drop=True), paths.reference() / name / f"{snapshot_date:%Y-%m-%d}.parquet")


def load(name: str, as_of: date | None = None) -> pd.DataFrame:
    """Latest snapshot with snapshot_date ≤ as_of (None = latest)."""
    files = sorted((paths.reference() / name).glob("*.parquet"))
    if as_of is not None:
        files = [f for f in files if f.stem <= f"{as_of:%Y-%m-%d}"]
    if not files:
        raise FileNotFoundError(f"no reference snapshot '{name}'" + (f" on or before {as_of}" if as_of else ""))
    return pd.read_parquet(files[-1])
