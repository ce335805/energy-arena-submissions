"""Regression tests for the final whole-branch review findings (Important 1–6)."""
import threading
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pipeline import challenges, daily, features, forecast_store, locking, manifest, submit
from pipeline.lake import backfill, export_legacy, store
from pipeline.lake.ingest.run import DatasetResult, IngestReport
from pipeline.steps import qa, score
from pipeline.tests import test_submit


# 1 ── solar night by sun elevation, not fixed December hours
def _solar(D, mw_at_hour):
    t = challenges.slots(D).tz_convert(challenges.TZ)
    return np.where(np.isin(t.hour, list(mw_at_hour)), 600.0, 0.0)


def test_solar_night_allows_midsummer_evening():
    D = date(2027, 6, 21)
    f = qa.check(D, {"4": _solar(D, {21})})
    assert not [x for x in f if x.rule == "solar_night"]


def test_solar_night_blocks_real_night_in_summer_and_winter():
    for D, h in [(date(2027, 6, 21), {1}), (date(2026, 12, 30), {21})]:
        f = qa.check(D, {"4": _solar(D, h)})
        assert [x for x in f if x.rule == "solar_night" and x.level == "block"], D


# 2 ── one lock for every writer; unique temp files; submit survives a missing forecast
def test_daily_main_waits_for_lock(lake):
    done = []
    with locking.lock():
        t = threading.Thread(target=lambda: done.append(daily.main(test_submit.D, targets=["20"], steps=["predict"],
                                                                   forecasters={"20": lambda D: np.full(96, 5e4)})))
        t.start(); t.join(0.5)
        assert not done and t.is_alive()
    t.join(10)
    assert done


def test_atomic_write_survives_concurrent_writers(lake, tmp_path):
    p = tmp_path / "part.parquet"
    frames = [pd.DataFrame({"x": np.full(20_000, float(i))}) for i in range(8)]
    errs = []
    def w(df):
        try:
            store.atomic_write_parquet(df, p)
        except Exception as e:                      # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=w, args=(f,)) for f in frames]
    [t.start() for t in ts]; [t.join() for t in ts]
    out = pd.read_parquet(p)
    assert not errs and out.x.nunique() == 1 and len(out) == 20_000
    assert not list(tmp_path.glob("*.tmp"))


def test_submit_skips_challenge_with_missing_forecast(lake, monkeypatch):
    test_submit._history(lake)
    test_submit._run(lake, {"20": 50_000.0})
    monkeypatch.setattr(forecast_store, "load_forecast", lambda *a, **k: (_ for _ in ()).throw(LookupError("gone")))
    rows, out = test_submit._submit(test_submit.Post())
    assert rows == [] and "gone" in out


# 3 ── failed export / failed model inputs block
def test_failed_export_blocks_every_challenge(lake):
    test_submit._history(lake)
    def boom():
        raise OSError("disk full")
    r = daily.main(test_submit.D, targets=["20", "2"], steps=["export", "predict", "qa"], export_fn=boom,
                   forecasters={"20": lambda D: np.full(96, 5e4), "2": lambda D: np.full(96, 80.0)})
    assert {c["status"] for c in r.challenges.values()} == {"blocked"}


def test_failed_input_dataset_blocks_only_dependent_challenges(lake):
    test_submit._history(lake)
    rep = IngestReport({"openmeteo/solar_points": DatasetResult(status="failed", error="ReadTimeout"),
                        "entsoe/load_actual": DatasetResult()})
    r = daily.main(test_submit.D, targets=["20", "4"], steps=["ingest", "predict", "qa"], ingest_fn=lambda **_: rep,
                   forecasters={"20": lambda D: np.full(96, 5e4), "4": lambda D: np.zeros(96)})
    assert r.challenges["4"]["status"] == "blocked" and r.challenges["20"]["status"] == "passed"


# 4 ── backfill refuses files the bridge wrote (would back-date live values)
def test_backfill_refuses_bridge_output(lake, tmp_path):
    out = tmp_path / "long"
    export_legacy.export(files=["load_entsoe.csv"], out_dir=out)
    with pytest.raises(RuntimeError, match="bridge"):
        backfill.import_legacy(legacy_dir=out, dry_run=False)


# 5 ── runs started after the deadline are hindcasts: flagged, not part of live scores
def test_hindcast_runs_flagged_and_not_live_scored(lake):
    from pipeline import report
    from pipeline.tests.helpers import ts_rows
    D = date(2026, 12, 27)                                   # deadline 12-26 18:00, long past
    t = challenges.slots(D)
    store.append_timeseries("power", ts_rows(series="load.actual.entsoe", start=t[0].isoformat(), n=96, values=np.full(96, 5e4)))
    r = daily.main(D, targets=["20"], steps=["predict"], forecasters={"20": lambda D: np.full(96, 51_000.0)})
    assert r.hindcast is True
    s = score.run(today=date(2026, 12, 29))
    assert s.hindcast.tolist() == [True]
    assert report.live_rmse("20", date(2026, 12, 29), 7)[1] == 0


# 6 ── feature cache keyed on the data, too
def test_feature_cache_rebuilds_when_data_stamp_changes(lake):
    calls = []
    def b(target, D):
        calls.append(1); return pd.DataFrame({"x": [float(len(calls))]})
    D = date(2026, 12, 30)
    features.get("solar", D, b, "v1", data_stamp="2026-12-29T09:00")
    features.get("solar", D, b, "v1", data_stamp="2026-12-29T09:00")
    a = features.get("solar", D, b, "v1", data_stamp="2026-12-29T13:00")
    assert len(calls) == 2 and a.x.iloc[0] == 2.0
