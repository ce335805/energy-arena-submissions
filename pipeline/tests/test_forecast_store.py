from datetime import date

import numpy as np
import pandas as pd
import pytest

from pipeline import forecast_store as fs
from pipeline.lake import asof

D = date(2026, 12, 30)
T0 = pd.Timestamp("2026-12-29 09:30", tz="UTC")


def test_save_then_load_roundtrip(lake):
    v = np.arange(96, dtype=float)
    fs.save_forecast("2026-12-30T093000", "4", "solar_10a", D, v, T0)
    s = fs.load_forecast(D, "4")
    assert np.allclose(s.to_numpy(), v)
    assert s.index[0] == pd.Timestamp("2026-12-30", tz="Europe/Berlin").tz_convert("UTC")


def test_two_runs_same_day_both_kept_latest_wins(lake):
    fs.save_forecast("r1", "4", "m", D, np.zeros(96), T0)
    fs.save_forecast("r2", "4", "m", D, np.ones(96), T0 + pd.Timedelta("1h"))
    assert (fs.load_forecast(D, "4") == 1).all()
    assert (fs.load_forecast(D, "4", run_id="r1") == 0).all()
    assert set(fs.read_all().run_id) == {"r1", "r2"}


def test_resave_same_run_replaces(lake):
    fs.save_forecast("r1", "4", "m", D, np.zeros(96), T0)
    fs.save_forecast("r1", "4", "m", D, np.ones(96), T0)
    assert len(fs.read_all()) == 96


def test_slot_count_must_match_local_day(lake):
    with pytest.raises(ValueError, match="92"):
        fs.save_forecast("r1", "20", "m", date(2027, 3, 28), np.zeros(96), T0)
    fs.save_forecast("r1", "20", "m", date(2027, 3, 28), np.zeros(92), T0)


def test_own_load_forecast_visible_as_of_issue_time(lake):
    fs.save_forecast("r1", "20", "load_16", D, np.full(96, 50_000.0), T0)
    end = pd.Timestamp("2026-12-31", tz="Europe/Berlin")
    assert asof.series("forecast.load.own", "2026-12-29", end, cutoff=T0 - pd.Timedelta("1s")).empty
    assert len(asof.series("forecast.load.own", "2026-12-29", end, cutoff=T0)) == 96
