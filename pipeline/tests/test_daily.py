import json
from datetime import date

import numpy as np
import pandas as pd

from pipeline import daily, forecast_store
from pipeline.lake import paths, store
from pipeline.lake.ingest.run import DatasetResult, IngestReport
from pipeline.tests.helpers import ts_rows

D = date(2026, 12, 30)


def _history(lake):
    for sid, table in [("load.actual.entsoe", "power"), ("solar.actual.entsoe", "power")]:
        n = int((pd.Timestamp("2026-12-29", tz="Europe/Berlin").tz_convert("UTC") - pd.Timestamp("2026-12-20", tz="UTC")) / pd.Timedelta("15min"))
        store.append_timeseries(table, ts_rows(series=sid, start="2026-12-20", n=n, values=np.full(n, 30_000.0)))


def _ingest_ok(**_):
    return IngestReport({"entsoe/load_actual": DatasetResult()})


def _fc(value):
    return lambda D: np.full(96, value)


def _boom(D):
    raise RuntimeError("solar exploded")


def _run(lake, **kw):
    _history(lake)
    args = dict(targets=["20", "4"], steps=["ingest", "predict", "qa"], ingest_fn=_ingest_ok,
                forecasters={"20": _fc(50_000.0), "4": _fc(0.0)})
    args.update(kw)
    return daily.main(D, **args)


def test_manifest_written_after_each_step(lake):
    run = _run(lake)
    p = paths.gold() / "runs" / D.isoformat() / f"{run.run_id}.json"
    m = json.loads(p.read_text())
    assert [s["name"] for s in m["steps"]] == ["ingest", "predict", "qa"]
    assert all(s["status"] == "ok" for s in m["steps"])
    assert m["status"] == "passed" and m["challenges"]["20"]["status"] == "passed"


def test_failed_target_does_not_block_others(lake):
    run = _run(lake, forecasters={"20": _fc(50_000.0), "4": _boom})
    assert run.challenges["4"]["status"] == "failed" and "exploded" in run.challenges["4"]["error"]
    assert run.challenges["20"]["status"] == "passed"
    assert len(forecast_store.load_forecast(D, "20")) == 96
    assert run.status == "failed"


def test_qa_block_marks_challenge_blocked(lake):
    run = _run(lake, forecasters={"20": _fc(50_000.0), "4": _fc(-5.0)})
    assert run.challenges["4"]["status"] == "blocked" and run.status == "blocked"


def test_rerun_creates_new_run_id_without_touching_previous(lake):
    a = _run(lake)
    b = daily.main(D, targets=["20"], steps=["ingest", "predict", "qa"], ingest_fn=_ingest_ok, forecasters={"20": _fc(51_000.0)})
    assert a.run_id != b.run_id
    runs = sorted((paths.gold() / "runs" / D.isoformat()).glob("*.json"))
    assert len(runs) == 2
    assert json.loads((runs[0].parent / f"{a.run_id}.json").read_text())["challenges"]["20"]["status"] == "passed"


def test_ingest_fallback_reaches_qa_as_warning(lake):
    rep = IngestReport({"entsoe/price_da_DE_LU": DatasetResult(status="fallback", used="energycharts/price_da_DE_LU")})
    run = _run(lake, ingest_fn=lambda **_: rep)
    assert any(f["rule"] == "fallback" for f in run.findings)
    assert run.status == "passed"


def test_targets_accept_names(lake):
    assert daily.resolve_targets(["load", "64", "price"]) == ["20", "64", "2"]


def test_daily_steps_without_export(lake):
    """The lake is the only data path: no export step, and a daily run never creates data/long."""
    assert daily.STEPS == ["ingest", "predict", "qa", "report"]
    _history(lake)
    r = daily.main(D, targets=["20"], steps=["ingest", "predict", "qa"], ingest_fn=_ingest_ok,
                   forecasters={"20": _fc(50_000.0)})
    assert r.challenges["20"]["status"] == "passed"
    assert not (lake / "long").exists() and not hasattr(paths, "LEGACY")
