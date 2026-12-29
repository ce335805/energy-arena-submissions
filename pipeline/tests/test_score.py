from datetime import date

import numpy as np
import pandas as pd

from pipeline import challenges, daily, forecast_store, report
from pipeline.lake import store
from pipeline.steps import score
from pipeline.tests import test_submit
from pipeline.tests.helpers import ts_rows

D1, D2 = date(2026, 12, 27), date(2026, 12, 28)
ISSUED = pd.Timestamp("2026-12-26 16:00", tz="UTC")


def _truth(values, D):
    start = challenges.slots(D)[0]
    store.append_timeseries("power", ts_rows(series="load.actual.entsoe", start=start.isoformat(), n=len(values), values=values))


def test_score_matches_hand_computed_rmse(lake):
    rng = np.random.default_rng(0)
    y = 50_000 + 3_000 * rng.standard_normal(96)
    p = y + rng.normal(200, 500, 96)
    _truth(y, D1)
    forecast_store.save_forecast("r1", "20", "load_m16_mlp", D1, p, ISSUED)
    s = score.run(today=date(2026, 12, 29))
    row = s[(s.challenge_id == "20") & (s.D == D1.isoformat())].iloc[0]
    e = p - y
    assert np.isclose(row.rmse, np.sqrt(np.mean(e ** 2))) and np.isclose(row.mae, np.abs(e).mean())
    assert np.isclose(row.bias, e.mean()) and np.isclose(row.r2, 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())
    assert row.truth_source == "load.actual.entsoe" and not row.submitted and row.run_id == "r1"
    assert len(score.read()) == 1                          # written to gold/scores


def test_score_skips_incomplete_truth_day(lake):
    _truth(np.full(96, 50_000.0), D1)
    _truth(np.full(60, 50_000.0), D2)                      # D2 truth stops at 15:00
    for D in (D1, D2):
        forecast_store.save_forecast("r1", "20", "load_m16_mlp", D, np.full(96, 51_000.0), ISSUED)
    s = score.run(today=date(2026, 12, 29))
    assert s.D.tolist() == [D1.isoformat()]


def test_report_created_even_when_qa_blocked(lake):
    test_submit._history(lake)
    run = daily.main(test_submit.D, targets=["20"], steps=["predict", "qa", "report"],
                     forecasters={"20": lambda D: np.full(96, -1.0)})
    assert run.challenges["20"]["status"] == "blocked"
    md = report.daily(test_submit.D, run)
    assert md.exists() and md.with_suffix(".png").exists()
    text = md.read_text()
    assert "blocked" in text and "bounds" in text          # QA findings table lists the blocking rule
    assert next(s for s in run.steps if s.name == "report").status == "ok"
