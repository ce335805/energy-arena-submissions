"""Ingest runner: fetch → bronze → clean → silver, per dataset, with fallbacks and a JSON-able report.

    python -m pipeline.lake.ingest.run [source ...] [--days-back N]
"""
from __future__ import annotations
import importlib
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

import pandas as pd

from .. import catalog, store

SOURCES = ["entsoe", "smard", "energycharts", "openmeteo", "yahoo"]


def default_registry() -> dict:
    reg = {}
    for s in SOURCES:
        try:
            reg[s] = (importlib.import_module(f"pipeline.lake.ingest.{s}"), importlib.import_module(f"pipeline.lake.clean.{s}"))
        except ModuleNotFoundError:
            pass
    return reg


@dataclass
class DatasetResult:
    status: str = "ok"                    # ok | fallback | failed
    rows_raw: int = 0
    rows_clean: int = 0
    max_valid_time: str | None = None
    error: str | None = None
    used: str | None = None               # source/dataset that delivered the data


@dataclass
class IngestReport:
    per_dataset: dict[str, DatasetResult] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps({k: asdict(v) for k, v in self.per_dataset.items()}, indent=1)

    @property
    def failed(self) -> list[str]:
        return [k for k, v in self.per_dataset.items() if v.status == "failed"]


def _write_clean(clean_df: pd.DataFrame, spec: dict) -> int:
    if clean_df.empty:
        return 0
    if "event_id" in clean_df.columns:
        return store.append_events(spec["table"], clean_df)
    n = 0
    tables = clean_df["series_id"].map(lambda s: catalog.get(s).table)
    for table, part in clean_df.groupby(tables):
        n += store.append_timeseries(table, part)
    return n


def _one(reg: dict, source: str, dataset: str, start: date, end: date) -> tuple[int, int, str | None]:
    ing, cln = reg[source]
    spec = ing.DATASETS[dataset]
    fetched_at = pd.Timestamp.now(tz="UTC")
    raw, meta = ing.fetch(dataset, start, end)
    store.write_raw(source, dataset, raw, meta, fetched_at)
    clean_df = cln.to_clean(dataset, raw, meta | {"source": source}, fetched_at)
    n = _write_clean(clean_df, spec)
    vt = clean_df["valid_time"] if "valid_time" in clean_df else clean_df.get("start")
    return len(raw), n, (None if vt is None or len(vt) == 0 else pd.Timestamp(vt.max()).isoformat())


def _fallbacks(source: str, dataset: str) -> list[str]:
    out = []
    for s in catalog.all_series():
        if s.source == source and s.dataset == dataset:
            out += [f for f in s.fallback if f not in out]
    return out


BREAKER = 2


def _is_connection_error(exc: BaseException) -> bool:
    """Host not reachable / not answering (as opposed to an HTTP error status from a live server)."""
    import requests
    e = exc
    while e is not None:
        if isinstance(e, (requests.ConnectionError, requests.Timeout, TimeoutError, ConnectionError)):
            return True
        e = e.__cause__ or e.__context__
    return False


def ingest(sources: list[str] | None = None, days_back: int | None = None, until: date | None = None, *,
           datasets: list[str] | None = None, registry: dict | None = None, today: date | None = None) -> IngestReport:
    """Run every dataset of the given sources. One failing dataset never stops the others."""
    reg = registry or default_registry()
    today = today or date.today()
    rep = IngestReport()
    for source in sources or list(reg):
        ing, _ = reg[source]
        unreachable = 0                                                 # consecutive connection failures
        for dataset, spec in ing.DATASETS.items():
            if datasets and dataset not in datasets:
                continue
            if unreachable >= BREAKER:                                  # circuit open: don't wait on a dead host
                rep.per_dataset[f"{source}/{dataset}"] = DatasetResult(
                    status="failed", error=f"source unreachable ({BREAKER} connection failures in a row), skipped")
                continue
            back, ahead = spec.get("window", (3, 1))
            start = today - timedelta(days=days_back if days_back is not None else back)
            end = until or today + timedelta(days=ahead)
            key, res = f"{source}/{dataset}", DatasetResult()
            try:
                res.rows_raw, res.rows_clean, res.max_valid_time = _one(reg, source, dataset, start, end)
                res.used = key
            except Exception as exc:                                    # noqa: BLE001 (report, don't crash)
                res.status, res.error = "failed", f"{type(exc).__name__}: {str(exc)[:300]}"
                unreachable = unreachable + 1 if _is_connection_error(exc) else 0
                for fb in _fallbacks(source, dataset):
                    fs, fd = fb.split("/")
                    if fs not in reg:
                        continue
                    try:
                        res.rows_raw, res.rows_clean, res.max_valid_time = _one(reg, fs, fd, start, end)
                        res.status, res.used = "fallback", fb
                        break
                    except Exception as exc2:                           # noqa: BLE001
                        res.error += f" | {fb}: {type(exc2).__name__}: {str(exc2)[:200]}"
            else:
                unreachable = 0
            rep.per_dataset[key] = res
    return rep


def main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sources", nargs="*")
    ap.add_argument("--days-back", type=int)
    ap.add_argument("--datasets", nargs="*")
    a = ap.parse_args(argv)
    rep = ingest(a.sources or None, a.days_back, datasets=a.datasets)
    for k, v in rep.per_dataset.items():
        print(f"{k:42s} {v.status:8s} raw {v.rows_raw:>7} new {v.rows_clean:>7}  max {v.max_valid_time}  {v.error or ''}")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
