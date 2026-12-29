import json

import pandas as pd
import pytest

from pipeline.lake import paths, store
from pipeline.tests.helpers import ts_rows


def test_append_is_idempotent(lake):
    rows = ts_rows()
    assert store.append_timeseries("power", rows) == 96
    assert store.append_timeseries("power", rows) == 0
    assert len(store.read_table("power")) == 96


def test_changed_value_adds_revision_row(lake):
    store.append_timeseries("power", ts_rows())
    rev = ts_rows(known_at="2026-12-05")
    rev.loc[10, "value"] = 999.0
    assert store.append_timeseries("power", rev) == 1
    t = store.read_table("power")
    assert len(t) == 97
    v = t[t.valid_time == rev.valid_time[10]].sort_values("known_at").value.tolist()
    assert v == [10.0, 999.0]


def test_partition_by_year(lake):
    store.append_timeseries("power", ts_rows(start="2025-12-31 23:00", n=8))
    parts = sorted(p.parent.name for p in (paths.silver() / "power").rglob("part.parquet"))
    assert parts == ["year=2025", "year=2026"]


def test_read_table_filters_and_empty(lake):
    assert store.read_table("power").empty
    store.append_timeseries("power", pd.concat([ts_rows(), ts_rows(series="solar.actual.entsoe")]))
    t = store.read_table("power", filters=[("series_id", "=", "solar.actual.entsoe")])
    assert set(t.series_id) == {"solar.actual.entsoe"} and len(t) == 96


def test_atomic_write_leaves_no_tmp(lake):
    p = lake / "x" / "part.parquet"
    store.atomic_write_parquet(pd.DataFrame({"a": [1]}), p)
    assert p.exists() and not list(p.parent.glob("*.tmp"))


def test_write_raw_strips_secrets(lake):
    meta = {"securityToken": "x", "params": {"api_key": "y", "start": "2026-12-01"}, "url": "u"}
    p = store.write_raw("entsoe", "load_actual", ts_rows(n=2), meta, pd.Timestamp("2026-12-29 10:00", tz="UTC"))
    m = json.loads(p.with_suffix(".json").read_text())
    assert "securityToken" not in m and "api_key" not in m["params"] and m["params"]["start"] == "2026-12-01"
    assert m["fetched_at"].startswith("2026-12-29T10:00")
    assert p.parent.name == "date=2026-12-29"


def test_write_raw_never_overwrites(lake):
    t = pd.Timestamp("2026-12-29 10:00", tz="UTC")
    store.write_raw("entsoe", "load_actual", ts_rows(n=2), {}, t)
    with pytest.raises(FileExistsError):
        store.write_raw("entsoe", "load_actual", ts_rows(n=2), {}, t)


def test_iter_raw_in_fetch_order(lake):
    for h in (12, 10):
        store.write_raw("entsoe", "load_actual", ts_rows(n=h), {}, pd.Timestamp(f"2026-12-29 {h}:00", tz="UTC"))
    got = [(len(df), m["fetched_at"][:13]) for df, m in store.iter_raw("entsoe", "load_actual")]
    assert got == [(10, "2026-12-29T10"), (12, "2026-12-29T12")]
    assert len(list(store.iter_raw("entsoe", "load_actual", since=pd.Timestamp("2026-12-29 11:00", tz="UTC")))) == 1


def _events(rev=1, avail=0.0):
    return pd.DataFrame({
        "event_id": ["m1"], "revision": [rev], "zone": ["DE_LU"], "docstatus": ["Active"],
        "businesstype": ["Planned maintenance"], "plant_type": ["Nuclear"], "unit_id": ["u"], "unit": ["U1"],
        "nominal_mw": [800.0], "available_mw": [avail],
        "start": pd.to_datetime(["2026-12-01"], utc=True), "end": pd.to_datetime(["2026-12-10"], utc=True),
        "known_at": pd.to_datetime(["2026-11-20"], utc=True), "source": ["entsoe"],
        "ingested_at": pd.to_datetime(["2026-12-29"], utc=True)})


def test_append_events_dedups_on_event_and_revision(lake):
    assert store.append_events("outages", _events()) == 1
    assert store.append_events("outages", _events()) == 0
    assert store.append_events("outages", _events(rev=2, avail=400.0)) == 1
    assert len(store.read_table("outages")) == 2


def _two_periods(rev=1):
    e = pd.concat([_events(rev=rev, avail=0.0), _events(rev=rev, avail=300.0)], ignore_index=True)
    e["start"] = pd.to_datetime(["2026-12-01", "2026-12-05"], utc=True)
    e["end"] = pd.to_datetime(["2026-12-05", "2026-12-10"], utc=True)
    return e


def test_append_events_keeps_every_availability_period(lake):
    """One REMIT message (event_id, revision) can carry several (start, end, available) periods: keep them all."""
    assert store.append_events("outages", _two_periods()) == 2
    assert store.append_events("outages", _two_periods()) == 0
    assert sorted(store.read_table("outages").available_mw) == [0.0, 300.0]
