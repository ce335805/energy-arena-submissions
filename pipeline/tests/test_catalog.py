import pandas as pd
import pytest

from pipeline.lake import catalog, schema


def test_every_series_has_known_table():
    for s in catalog.all_series():
        assert s.table in catalog.TABLES, s.id


def test_tso_forecasts_are_not_model_inputs():
    tso = [s for s in catalog.all_series() if ".forecast.tso" in s.id]
    assert len(tso) == 4
    assert all(s.model_input is False for s in tso)


def test_pattern_series_resolve():
    s = catalog.get("wx.wind_speed_100m.d1.onshore.NI_EastFrisia")
    assert s.table == "weather_wind_onshore" and s.model_input
    assert catalog.get("wx.shortwave_radiation.d2.solar_grid.48_12").table == "weather_solar_grid"


def test_unknown_series_raises():
    with pytest.raises(KeyError):
        catalog.get("does.not.exist")


def _ts_rows(**over):
    df = pd.DataFrame({
        "series_id": ["load.actual.entsoe"],
        "valid_time": pd.to_datetime(["2026-12-01 00:00"], utc=True),
        "value": [1.0],
        "known_at": pd.to_datetime(["2026-12-01 01:00"], utc=True),
        "source": ["entsoe"],
        "ingested_at": pd.to_datetime(["2026-12-02"], utc=True),
    })
    for k, v in over.items():
        df[k] = v
    return df


def test_validate_rejects_naive_timestamps():
    with pytest.raises(ValueError, match="valid_time"):
        schema.validate(_ts_rows(valid_time=pd.to_datetime(["2026-12-01"])), "timeseries")


def test_validate_rejects_missing_column():
    with pytest.raises(ValueError, match="known_at"):
        schema.validate(_ts_rows().drop(columns="known_at"), "timeseries")


def test_validate_orders_and_casts_columns():
    df = schema.validate(_ts_rows()[::-1].iloc[:, ::-1].assign(value=[3]), "timeseries")
    assert list(df.columns) == schema.TIMESERIES.names
    assert df["value"].dtype == "float64"


def test_known_at_rules():
    vt = pd.DatetimeIndex(pd.to_datetime(["2026-12-29 13:00"], utc=True))     # 14:00 Berlin
    assert catalog.get("load.actual.entsoe").known_at(vt)[0] == pd.Timestamp("2026-12-29 14:00", tz="UTC")
    # price for D is known D−1 13:00 Berlin = 12:00 UTC in winter
    assert catalog.get("price.da.DE_LU").known_at(vt)[0] == pd.Timestamp("2026-12-28 12:00", tz="UTC")
    # previous_day1 for 14:00 Berlin on D: issued 24 h earlier + 4 h delay = D−1 18:00 Berlin
    s = catalog.get("wx.wind_speed_100m.d1.onshore.NI_EastFrisia")
    assert s.known_at(vt)[0] == pd.Timestamp("2026-12-28 17:00", tz="UTC")
    s2 = catalog.get("wx.wind_speed_100m.d2.onshore.NI_EastFrisia")
    assert s2.known_at(vt)[0] == pd.Timestamp("2026-12-27 17:00", tz="UTC")
    with pytest.raises(ValueError):
        catalog.get("forecast.load.own").known_at(vt)
