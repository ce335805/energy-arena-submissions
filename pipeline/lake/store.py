"""Atomic Parquet I/O for the lake.

bronze: write_raw / iter_raw. One immutable file per fetch, plus a .json with the request metadata (secrets stripped).
silver: append_timeseries / append_events / read_table. Yearly partitions, change-only appends, atomic rewrites.
"""
from __future__ import annotations
import json
import contextlib
import os
import tempfile
import re
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from . import catalog, paths, schema

SECRET = re.compile(r"token|key|secret|password", re.I)
EPS = 1e-9


def atomic_write_parquet(df: pd.DataFrame, path: Path, arrow_schema: pa.Schema | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, schema=arrow_schema, preserve_index=arrow_schema is None)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")   # unique per writer
    os.close(fd)
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)
        raise


# ── bronze ──────────────────────────────────────────────────────────────────────────────────────────────────
def _strip(obj):
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if not SECRET.search(str(k))}
    if isinstance(obj, (list, tuple)):
        return [_strip(v) for v in obj]
    return obj


def write_raw(source: str, dataset: str, df: pd.DataFrame, meta: dict, fetched_at: pd.Timestamp) -> Path:
    """Store one fetch as received. Never overwrites (raises FileExistsError)."""
    t = pd.Timestamp(fetched_at).tz_convert("UTC")
    p = paths.bronze() / source / dataset / f"date={t:%Y-%m-%d}" / f"{t:%H%M%S%f}.parquet"
    if p.exists():
        raise FileExistsError(p)
    m = _strip(dict(meta)) | {"source": source, "dataset": dataset, "fetched_at": t.isoformat(), "rows": len(df)}
    atomic_write_parquet(df, p)
    p.with_suffix(".json").write_text(json.dumps(m, indent=1, default=str))
    return p


def iter_raw(source: str, dataset: str, since: pd.Timestamp | None = None) -> Iterator[tuple[pd.DataFrame, dict]]:
    """Yield (frame, meta) of every stored fetch, oldest first; since = only fetches at or after this time."""
    base = paths.bronze() / source / dataset
    metas = []
    for j in base.glob("date=*/*.json"):
        m = json.loads(j.read_text())
        if since is None or pd.Timestamp(m["fetched_at"]) >= since:
            metas.append((m["fetched_at"], j))
    for _, j in sorted(metas):
        yield pd.read_parquet(j.with_suffix(".parquet")), json.loads(j.read_text())


# ── silver ──────────────────────────────────────────────────────────────────────────────────────────────────
def _table_dir(table: str) -> Path:
    if table not in catalog.TABLES:
        raise KeyError(f"unknown silver table '{table}'")
    return paths.silver() / table


def _year_col(df: pd.DataFrame, kind: str) -> pd.Series:
    return (df["valid_time"] if kind == "timeseries" else df["start"]).dt.year


def _merge_timeseries(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep a new row only if its key is unseen or its value differs from the latest value known before it."""
    new = new.sort_values(["series_id", "valid_time", "known_at"], kind="stable")
    both = pd.concat([old.assign(_new=False), new.assign(_new=True)], ignore_index=True)
    both = both.sort_values(["series_id", "valid_time", "known_at", "_new"], kind="stable")
    prev = both.groupby(["series_id", "valid_time"], sort=False)["value"].shift()
    v = both["value"]
    has_prev = both.groupby(["series_id", "valid_time"], sort=False).cumcount().gt(0)
    same = ((v - prev).abs() <= EPS) | (v.isna() & prev.isna() & has_prev)       # NaN → NaN is "unchanged" too
    keep = ~both["_new"] | ~same
    added = int((both["_new"] & keep).sum())
    return both[keep].drop(columns="_new").reset_index(drop=True), added


def _merge_events(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    key = schema.KEYS["events"]
    seen = pd.MultiIndex.from_frame(old[key]) if len(old) else pd.MultiIndex.from_tuples([], names=key)
    new = new.drop_duplicates(key, keep="last")
    fresh = new[~pd.MultiIndex.from_frame(new[key]).isin(seen)]
    return pd.concat([old, fresh], ignore_index=True), len(fresh)


def _append(table: str, rows: pd.DataFrame, kind: str) -> int:
    if catalog.TABLES[table] != kind:
        raise ValueError(f"table '{table}' holds {catalog.TABLES[table]}, not {kind}")
    rows = schema.validate(rows, kind)
    if rows.empty:
        return 0
    added = 0
    for year, part in rows.groupby(_year_col(rows, kind)):
        p = _table_dir(table) / f"year={year}" / "part.parquet"
        old = pd.read_parquet(p) if p.exists() else rows.iloc[:0]
        merged, n = (_merge_timeseries if kind == "timeseries" else _merge_events)(old, part)
        if n:
            atomic_write_parquet(schema.validate(merged, kind), p, schema.SCHEMAS[kind])
        added += n
    return added


def append_timeseries(table: str, rows: pd.DataFrame) -> int:
    """Change-only append into a timeseries table; returns the number of rows added."""
    return _append(table, rows, "timeseries")


def append_events(table: str, rows: pd.DataFrame) -> int:
    """Append unseen (event_id, revision, start, end) rows into an events table; returns the number added."""
    return _append(table, rows, "events")


def read_table(table: str, filters: list | None = None) -> pd.DataFrame:
    """All partitions of a silver table (pyarrow filter list, e.g. [("series_id", "in", [...])])."""
    d = _table_dir(table)
    kind = catalog.TABLES[table]
    files = sorted(d.glob("year=*/part.parquet"))
    if not files:
        return schema.SCHEMAS[kind].empty_table().to_pandas()
    dset = ds.dataset([str(f) for f in files], schema=schema.SCHEMAS[kind], format="parquet")
    expr = pq.filters_to_expression(filters) if filters else None
    return dset.to_table(filter=expr).to_pandas()
