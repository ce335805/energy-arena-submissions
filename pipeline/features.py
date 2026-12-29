"""Feature layer cache: data/gold/features/<target>/<feature_version>/<D>__<data hash>.parquet.

Key = (target, feature_version, D, data_stamp). feature_version = short hash of the builder's source code + config;
data_stamp = what the inputs were (e.g. the run's max known_at per silver table). Code, config OR data changing
invalidates the entry (replaces the old 'prepared' marker logic, which reused caches for 3 h whatever changed).
"""
from __future__ import annotations
import hashlib
import inspect
import json
import shutil
import time
from datetime import date
from typing import Callable

import pandas as pd

from .lake import paths, store


def _root(target: str):
    return paths.gold() / "features" / target


def version_of(builder: Callable, config: dict) -> str:
    src = inspect.getsource(builder)
    blob = src + "\n" + json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def get(target: str, D: date, builder: Callable, feature_version: str, *, data_stamp) -> pd.DataFrame:
    d = _root(target) / feature_version
    h = hashlib.sha256(json.dumps(data_stamp, sort_keys=True, default=str).encode()).hexdigest()[:10]
    p = d / f"{D.isoformat()}__{h}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = builder(target, D)
    d.mkdir(parents=True, exist_ok=True)
    (d / ".created").exists() or (d / ".created").write_text(str(time.time_ns()))
    store.atomic_write_parquet(df, p)
    return pd.read_parquet(p)                       # same dtypes on hit and miss


def versions(target: str) -> list[str]:
    r = _root(target)
    return [v.name for v in r.iterdir() if v.is_dir()] if r.exists() else []


def gc(keep: int = 2) -> None:
    """Delete all but the `keep` most recently created versions per target."""
    root = paths.gold() / "features"
    if not root.exists():
        return
    for t in root.iterdir():
        vs = sorted((v for v in t.iterdir() if v.is_dir()),
                    key=lambda v: int((v / ".created").read_text()) if (v / ".created").exists() else 0)
        for v in vs[:-keep] if keep else vs:
            shutil.rmtree(v)
