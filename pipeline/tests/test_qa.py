from datetime import date

import numpy as np
import pandas as pd

from pipeline.lake import store
from pipeline.steps import qa
from pipeline.tests.helpers import ts_rows

D = date(2026, 12, 30)


def _load_history(lake, until="2026-12-29 00:00"):
    """load actuals up to (Berlin) `until` exclusive."""
    end = pd.Timestamp(until, tz="Europe/Berlin").tz_convert("UTC")
    n = int((end - pd.Timestamp("2026-12-20", tz="UTC")) / pd.Timedelta("15min"))
    store.append_timeseries("power", ts_rows(start="2026-12-20", n=n, values=np.full(n, 50_000.0)))


def _levels(findings, rule=None):
    return [f.level for f in findings if rule is None or f.rule == rule]


def test_qa_blocks_nan(lake):
    _load_history(lake)
    v = np.full(96, 50_000.0); v[5] = np.nan
    assert "block" in _levels(qa.check(D, {"20": v}), "finite")


def test_qa_blocks_wrong_slot_count(lake):
    _load_history(lake)
    assert "block" in _levels(qa.check(D, {"20": np.full(95, 50_000.0)}), "slots")


def test_qa_blocks_negative_solar(lake):
    v = np.zeros(96); v[48] = -10.0
    assert "block" in _levels(qa.check(D, {"4": v}), "bounds")


def test_qa_blocks_solar_at_night(lake):
    v = np.zeros(96); v[4] = 500.0                      # 01:00 local
    assert "block" in _levels(qa.check(D, {"4": v}), "solar_night")


def test_qa_blocks_when_history_until_not_covered(lake):
    _load_history(lake, until="2026-12-28 12:00")      # D−2 = 12-28 only half there
    f = qa.check(D, {"20": np.full(96, 50_000.0)})
    assert "block" in _levels(f, "freshness")


def test_qa_passes_clean_load(lake):
    _load_history(lake)
    assert qa.check(D, {"20": np.full(96, 50_000.0)}) == []


def test_qa_warns_on_fallback(lake):
    _load_history(lake)
    f = qa.check(D, {"20": np.full(96, 50_000.0)}, fallbacks=["entsoe/price_da_DE_LU → energycharts"])
    assert _levels(f, "fallback") == ["warn"]


def test_qa_warns_on_large_day_over_day_jump(lake):
    _load_history(lake)
    f = qa.check(D, {"20": np.full(96, 50_000.0)}, previous={"20": np.full(96, 20_000.0)})
    assert _levels(f, "day_over_day") == ["warn"]


def test_blocked_helper():
    assert qa.blocked([qa.Finding("warn", "20", "x", ""), qa.Finding("block", "4", "y", "")]) == {"4"}
