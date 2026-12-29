import numpy as np
import pandas as pd

from pipeline.lake import asof, store
from pipeline.tests.helpers import ts_rows

T1, T2 = pd.Timestamp("2026-12-02", tz="UTC"), pd.Timestamp("2026-12-05", tz="UTC")
START, END = pd.Timestamp("2026-12-01", tz="UTC"), pd.Timestamp("2026-12-02", tz="UTC")


def _revised(lake):
    store.append_timeseries("power", ts_rows(values=np.full(96, 10.0), known_at=T1))
    store.append_timeseries("power", ts_rows(values=np.full(96, 12.0), known_at=T2))


def test_asof_returns_value_known_at_cutoff(lake):
    _revised(lake)
    mid = asof.series("load.actual.entsoe", START, END, cutoff=pd.Timestamp("2026-12-03", tz="UTC"))
    assert len(mid) == 96 and (mid == 10.0).all()
    assert (asof.series("load.actual.entsoe", START, END) == 12.0).all()


def test_asof_excludes_not_yet_known(lake):
    store.append_timeseries("power", ts_rows())              # known 1 h after each valid time
    s = asof.series("load.actual.entsoe", START, END, cutoff=pd.Timestamp("2026-12-01 06:00", tz="UTC"))
    assert s.index.max() == pd.Timestamp("2026-12-01 05:00", tz="UTC")   # known exactly at the cutoff counts
    assert len(s) == 21


def test_series_window_is_half_open_and_named(lake):
    store.append_timeseries("power", ts_rows(n=200))
    s = asof.series("load.actual.entsoe", START, END)
    assert s.index[0] == START and s.index[-1] == END - pd.Timedelta("15min")
    assert s.name == "load.actual.entsoe" and str(s.index.tz) == "UTC"


def test_frame_aligns_columns(lake):
    store.append_timeseries("power", pd.concat([ts_rows(n=96), ts_rows(series="solar.actual.entsoe", n=48)]))
    f = asof.frame(["load.actual.entsoe", "solar.actual.entsoe"], START, END)
    assert list(f.columns) == ["load.actual.entsoe", "solar.actual.entsoe"]
    assert len(f) == 96 and f["solar.actual.entsoe"].isna().sum() == 48


def test_events_latest_revision_known_at_cutoff(lake):
    from pipeline.tests.test_store import _events
    e1, e2 = _events(rev=1, avail=0.0), _events(rev=2, avail=400.0)
    e2["known_at"] = pd.to_datetime(["2026-11-25"], utc=True)
    store.append_events("outages", pd.concat([e1, e2]))
    early = asof.events("outages", "DE_LU", cutoff=pd.Timestamp("2026-11-22", tz="UTC"))
    late = asof.events("outages", "DE_LU", cutoff=pd.Timestamp("2026-11-30", tz="UTC"))
    assert early.available_mw.tolist() == [0.0] and late.available_mw.tolist() == [400.0]


def test_events_latest_revision_keeps_all_periods(lake):
    from pipeline.tests.test_store import _two_periods
    store.append_events("outages", _two_periods(rev=1))
    e = asof.events("outages", "DE_LU")
    assert sorted(e.available_mw) == [0.0, 300.0]
