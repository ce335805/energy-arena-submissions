"""research/shared/lakeio.py: silver → the pandas shapes the research loaders return (latest values)."""
import sys

import numpy as np
import pandas as pd
import pytest

from pipeline.lake import asof, paths, reference, store
from pipeline.tests.helpers import ts_rows

if str(paths.ROOT / "research") not in sys.path:
    sys.path.insert(0, str(paths.ROOT / "research"))
from shared import lakeio  # noqa: E402

T1, T2 = pd.Timestamp("2026-12-02", tz="UTC"), pd.Timestamp("2026-12-05", tz="UTC")


def test_series_returns_latest_revision(lake):
    store.append_timeseries("power", ts_rows(values=np.full(96, 10.0), known_at=T1))
    store.append_timeseries("power", ts_rows(values=np.full(96, 12.0), known_at=T2))
    s = lakeio.series("load.actual.entsoe")
    assert len(s) == 96 and (s == 12.0).all()
    assert s.name == "load.actual.entsoe" and str(s.index.tz) == "UTC"


def test_missing_series_raises_lookup_error(lake):
    with pytest.raises(LookupError, match="load.actual.smard"):
        lakeio.series("load.actual.smard")


def test_tso_series_rejected_for_model_purpose(lake):
    store.append_timeseries("benchmarks", ts_rows(series="load.forecast.tso"))
    with pytest.raises(ValueError, match="benchmark"):
        lakeio.series("load.forecast.tso")
    with pytest.raises(ValueError, match="benchmark"):
        asof.series("load.forecast.tso", "2026-12-01", "2026-12-02")


def test_tso_series_allowed_for_benchmark(lake):
    store.append_timeseries("benchmarks", ts_rows(series="load.forecast.tso"))
    assert len(lakeio.series("load.forecast.tso", purpose="benchmark")) == 96
    assert len(asof.series("load.forecast.tso", "2026-12-01", "2026-12-02", purpose="benchmark")) == 96


def test_wide_columns_renamed_and_ordered(lake):
    store.append_timeseries("prices", ts_rows(series="price.da.NL", n=24, freq="1h", source="energycharts"))
    store.append_timeseries("prices", ts_rows(series="price.da.FR", n=24, freq="1h", source="energycharts"))
    w = lakeio.wide({"FR": "price.da.FR", "NL": "price.da.NL"})
    assert list(w.columns) == ["FR", "NL"] and len(w) == 24
    assert w.index.name is None and w.columns.name is None


def test_wide_grid_keeps_all_nan_rows(lake):
    v = np.arange(10, dtype=float)
    rows = ts_rows(series="wx.temperature_2m.d1.pop8", start="2021-01-01 05:00", n=10, freq="1h", values=v)
    rows = rows[~rows.valid_time.dt.hour.isin([8, 9, 10])]                       # a 3-hour gap
    store.append_timeseries("weather_temp", rows)
    w = lakeio.wide({"previous_day1": "wx.temperature_2m.d1.pop8"}, grid=(pd.Timestamp("2021-01-01", tz="UTC"), "1h"))
    assert w.index[0] == pd.Timestamp("2021-01-01", tz="UTC") and len(w) == 15   # 00:00 … 14:00
    assert w.previous_day1.isna().sum() == 5 + 3


def test_weather_columns_full_grid_in_legacy_order(lake):
    reference.save("weather_points_offshore", pd.DataFrame(
        {"name": ["A", "B"], "lat": [54.0, 55.0], "lon": [6.0, 7.0], "gw": [1.0, 1.0], "region": ["NS", "NS"]}),
        pd.Timestamp("2026-12-01").date())
    store.append_timeseries("weather_wind_offshore",
                            ts_rows(series="wx.wind_speed_100m.d1.offshore.A", n=3, freq="1h", source="openmeteo"))
    w = lakeio.weather("wind_offshore_points")
    vars_ = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m", "temperature_2m"]
    assert list(w.columns) == [f"{v}_previous_day{k}|{p}" for p in "AB" for v in vars_ for k in (1, 2)]
    assert w["wind_speed_100m_previous_day1|A"].notna().all() and w.drop(columns="wind_speed_100m_previous_day1|A").isna().all().all()


def test_weather_unknown_dataset_raises(lake):
    with pytest.raises(KeyError):
        lakeio.weather("wind_onshore_dense")


def test_capacity_index_is_local_year(lake):
    vt = pd.DatetimeIndex(["2024-01-01", "2025-01-01"]).tz_localize("Europe/Berlin").tz_convert("UTC")
    rows = ts_rows(series="solar.capacity.entsoe", n=2, values=np.array([80e3, 95e3]))
    store.append_timeseries("power", rows.assign(valid_time=vt))
    c = lakeio.capacity("solar.capacity.entsoe")
    assert list(c.index) == [2024, 2025] and c.index.dtype == "int64"
    assert c.name == "capacity_mw" and c.index.name is None


def test_daily_fuel_index_is_local_trading_date(lake):
    vt = pd.DatetimeIndex(["2026-12-01", "2026-12-02"]).tz_localize("Europe/Berlin").tz_convert("UTC")
    for sid, v in (("fuel.gas_ttf", [30.0, 31.0]), ("fuel.co2", [70.0, 71.0])):
        store.append_timeseries("market", ts_rows(series=sid, n=2, values=np.array(v), source="yahoo").assign(valid_time=vt))
    f = lakeio.daily_fuel()
    assert list(f.columns) == ["gas_ttf", "co2"]
    assert list(f.index) == [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")] and f.index.tz is None


def test_outages_legacy_columns_and_dtypes(lake):
    t = pd.Timestamp("2026-12-01", tz="UTC")
    ev = pd.DataFrame({"event_id": ["m1", "m1", "m2"], "revision": [1, 2, 1], "zone": ["FR", "FR", "DE_LU"],
                       "docstatus": "A05", "businesstype": "A53", "plant_type": "Nuclear", "unit_id": "u", "unit": "U",
                       "nominal_mw": 1000.0, "available_mw": [0.0, 500.0, 0.0], "start": t, "end": t + pd.Timedelta("1D"),
                       "known_at": t - pd.Timedelta("1D"), "source": "entsoe", "ingested_at": t})
    store.append_events("outages", ev)
    o = lakeio.outages("FR")
    assert list(o.columns) == ["created", "mrid", "revision", "docstatus", "businesstype", "plant_type",
                               "production_resource_id", "production_resource_name", "nominal_power", "avail_qty",
                               "start", "end"]
    assert len(o) == 2 and list(o.revision) == [1, 2] and o.revision.dtype == "int64"   # every revision, not only the latest
    assert str(o.created.dt.tz) == "UTC" and list(o.index) == [0, 1]


def test_reference_latest_snapshot(lake):
    reference.save("holidays", pd.DataFrame({"date": ["2026-12-25"]}), pd.Timestamp("2026-01-01").date())
    reference.save("holidays", pd.DataFrame({"date": ["2026-12-25", "2026-12-26"]}), pd.Timestamp("2026-06-01").date())
    assert len(lakeio.reference("holidays")) == 2
