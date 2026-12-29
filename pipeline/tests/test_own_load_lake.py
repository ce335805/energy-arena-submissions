"""Own load forecast (load model 16 base) in silver: series forecast.load.m16_base.s00…s95, day × 96 wall-clock slots."""
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pipeline.lake import catalog, paths, store

if str(paths.ROOT / "research") not in sys.path:
    sys.path.insert(0, str(paths.ROOT / "research"))
from shared import own_load  # noqa: E402

ISSUED = pd.Timestamp("2026-12-29 16:00", tz="UTC")


def _matrix(days, offset=0.0):
    M = pd.DataFrame(np.arange(len(days) * 96, dtype=float).reshape(len(days), 96) + offset,
                     index=pd.DatetimeIndex(pd.to_datetime(days)))
    M.columns = range(96)
    return M


def test_catalog_knows_96_base_slots():
    s = catalog.get("forecast.load.m16_base.s95")
    assert s.table == "own_forecasts" and s.model_input
    with pytest.raises(KeyError):
        catalog.get("forecast.load.m16_base.s96")


def test_daily_matrix_roundtrip(lake):
    M = _matrix(["2026-12-28", "2026-12-29"])
    own_load.save(M, ISSUED)
    days = pd.date_range("2026-12-27", "2026-12-29")
    out = own_load.daily(days)
    assert list(out.index) == list(days) and list(out.columns) == list(range(96))
    assert out.loc["2026-12-27"].isna().all()                                   # missing day → NaN row
    pd.testing.assert_frame_equal(out.loc["2026-12-28":], M, check_freq=False)


def test_daily_matrix_dst_spring_and_autumn(lake):
    """92- and 100-slot days keep all 96 wall-clock values (the UTC encoding of forecast.load.own lost 4 on spring days)."""
    M = _matrix(["2027-03-28", "2026-10-25"])
    own_load.save(M, ISSUED)
    out = own_load.daily(pd.DatetimeIndex(["2027-03-28", "2026-10-25"]))
    np.testing.assert_array_equal(out.to_numpy(), M.to_numpy())


def test_export_writes_base_series_not_submitted_series(lake):
    own_load.save(_matrix(["2026-12-30"]), ISSUED)
    t = store.read_table("own_forecasts")
    assert t.series_id.str.startswith("forecast.load.m16_base.s").all() and t.series_id.nunique() == 96
    assert (t.known_at == ISSUED).all()
    assert t.valid_time.min() == pd.Timestamp("2026-12-30", tz="Europe/Berlin").tz_convert("UTC")


def test_revised_day_latest_value_wins(lake):
    own_load.save(_matrix(["2026-12-30"]), ISSUED)
    own_load.save(_matrix(["2026-12-30"], offset=0.5), ISSUED + pd.Timedelta("1h"))
    assert own_load.daily(pd.DatetimeIndex(["2026-12-30"])).iloc[0, 0] == 0.5


def test_daily_without_data_raises(lake):
    with pytest.raises(LookupError, match="m16_base"):
        own_load.daily(pd.DatetimeIndex(["2026-12-30"]))


def test_has_day_reads_silver(lake):
    assert not own_load.has_day(date(2026, 12, 30))
    own_load.save(_matrix(["2026-12-30"]), ISSUED)
    assert own_load.has_day(date(2026, 12, 30)) and not own_load.has_day(date(2026, 12, 31))


def test_ensure_own_load_reads_silver(lake, monkeypatch):
    sys.path.insert(0, str(paths.ROOT / "pipeline"))
    import arenalib as A
    calls = []
    monkeypatch.setattr(A.subprocess, "run", lambda *a, **k: calls.append(a) or type("R", (), {"returncode": 0})())
    own_load.save(_matrix(["2026-12-30"]), ISSUED)
    A.ensure_own_load(date(2026, 12, 30))
    assert calls == []                                                          # present → no load forecaster run
    with pytest.raises(RuntimeError, match="2026-12-31"):
        A.ensure_own_load(date(2026, 12, 31))                                   # fake run produced nothing
    assert len(calls) == 1


def test_migration_reads_csv_with_deadline_known_at(lake, tmp_path):
    from pipeline.lake.migrations import own_load_base
    csv = tmp_path / "own16.csv"
    M = _matrix(["2026-12-29", "2026-12-30"]); M.index = M.index.date; M.index.name = "day"
    M.to_csv(csv)
    assert own_load_base.migrate(csv) == 2 * 96
    assert own_load_base.migrate(csv) == 0                                      # idempotent
    t = store.read_table("own_forecasts")
    d30 = t[t.valid_time == pd.Timestamp("2026-12-30", tz="Europe/Berlin").tz_convert("UTC")]
    deadline = pd.Timestamp("2026-12-29 18:00", tz="Europe/Berlin").tz_convert("UTC")
    assert (d30.known_at <= deadline).all() and (t.source == "legacy").all()
    out = own_load.daily(pd.DatetimeIndex(["2026-12-29", "2026-12-30"]))
    np.testing.assert_array_equal(out.to_numpy(), M.to_numpy())
