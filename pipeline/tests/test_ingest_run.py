import json
from datetime import date
from types import SimpleNamespace

import pandas as pd

from pipeline.lake import asof
from pipeline.lake.ingest import run as ingest_run


def _ok_fetch(dataset, start, end):
    vt = pd.date_range("2026-12-01", periods=4, freq="15min", tz="UTC")
    return pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0]}, index=vt), {"url": "x", "params": {"securityToken": "s"}}


def _boom(dataset, start, end):
    raise RuntimeError("HTTP 599 overloaded")


def _to_clean(series):
    def f(dataset, raw, meta, fetched_at):
        return pd.DataFrame({"series_id": series, "valid_time": raw.index, "value": raw["value"].to_numpy(),
                             "known_at": fetched_at, "source": meta["source"], "ingested_at": fetched_at})
    return f


SPEC = {"window": (3, 1)}


def _registry(entsoe_fetch, with_fallback=True):
    reg = {
        "entsoe": (SimpleNamespace(DATASETS={"price_da_DE_LU": SPEC, "load_actual": SPEC}, fetch=entsoe_fetch),
                   SimpleNamespace(to_clean=lambda d, r, m, t: _to_clean(
                       {"price_da_DE_LU": "price.da.DE_LU", "load_actual": "load.actual.entsoe"}[d])(d, r, m, t))),
    }
    if with_fallback:
        reg["energycharts"] = (SimpleNamespace(DATASETS={"price_da_DE_LU": SPEC}, fetch=_ok_fetch),
                               SimpleNamespace(to_clean=_to_clean("price.da.DE_LU")))
    return reg


def test_failure_of_one_dataset_does_not_stop_others(lake):
    def fetch(dataset, start, end):
        return _boom(dataset, start, end) if dataset == "price_da_DE_LU" else _ok_fetch(dataset, start, end)
    rep = ingest_run.ingest(["entsoe"], registry=_registry(fetch, with_fallback=False), today=date(2026, 12, 29))
    assert rep.per_dataset["entsoe/load_actual"].status == "ok"
    assert rep.per_dataset["entsoe/load_actual"].rows_clean == 4
    assert rep.per_dataset["entsoe/price_da_DE_LU"].status == "failed"
    assert "599" in rep.per_dataset["entsoe/price_da_DE_LU"].error


def test_fallback_used_and_reported(lake):
    rep = ingest_run.ingest(["entsoe"], registry=_registry(_boom), today=date(2026, 12, 29))
    r = rep.per_dataset["entsoe/price_da_DE_LU"]
    assert r.status == "fallback" and r.used == "energycharts/price_da_DE_LU" and r.rows_clean == 4
    from pipeline.lake import store
    t = store.read_table("prices")
    assert set(t.source) == {"energycharts"}
    assert len(asof.series("price.da.DE_LU", "2026-12-01", "2026-12-02")) == 4


def test_report_serialises_to_json(lake):
    rep = ingest_run.ingest(["entsoe"], registry=_registry(_ok_fetch), today=date(2026, 12, 29))
    d = json.loads(rep.to_json())
    assert d["entsoe/load_actual"]["status"] == "ok"
    assert d["entsoe/load_actual"]["max_valid_time"].startswith("2026-12-01T00:45")


def test_window_from_spec(lake):
    seen = {}
    def fetch(dataset, start, end):
        seen[dataset] = (start, end)
        return _ok_fetch(dataset, start, end)
    ingest_run.ingest(["entsoe"], registry=_registry(fetch), today=date(2026, 12, 29), datasets=["load_actual"])
    assert seen == {"load_actual": (date(2026, 12, 26), date(2026, 12, 30))}


def test_unreachable_source_is_skipped_after_two_connection_failures(lake):
    import requests
    calls = []
    def dead(dataset, start, end):
        calls.append(dataset); raise requests.ConnectionError("Max retries exceeded (connect timeout)")
    ds = {f"price_da_{z}": SPEC for z in ["FR", "NL", "BE", "AT"]}
    reg = {"energycharts": (SimpleNamespace(DATASETS=ds, fetch=dead), SimpleNamespace(to_clean=_to_clean("x")))}
    rep = ingest_run.ingest(["energycharts"], registry=reg, today=date(2026, 12, 29))
    assert calls == ["price_da_FR", "price_da_NL"]                       # breaker open after 2
    assert len(rep.failed) == 4 and "unreachable" in rep.per_dataset["energycharts/price_da_AT"].error


def test_http_errors_do_not_trip_the_breaker(lake):
    calls = []
    def overloaded(dataset, start, end):
        calls.append(dataset); return _boom(dataset, start, end)        # RuntimeError("HTTP 599 …")
    ds = {f"d{i}": SPEC for i in range(3)}
    reg = {"entsoe": (SimpleNamespace(DATASETS=ds, fetch=overloaded), SimpleNamespace(to_clean=_to_clean("x")))}
    ingest_run.ingest(["entsoe"], registry=reg, today=date(2026, 12, 29))
    assert len(calls) == 3
