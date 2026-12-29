from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.lake.clean import openmeteo as clean

FX = Path(__file__).parent / "fixtures" / "openmeteo"
LATE = pd.Timestamp("2027-06-01", tz="UTC")            # a backfill long after the fact → catalog rule applies
PTS_TEMP = pd.read_parquet(FX / "points_temp.parquet")


def _wind(fetched_at=LATE):
    return clean.to_clean("wind_onshore_points", pd.read_parquet(FX / "wind_onshore_points.parquet"),
                          {"source": "openmeteo"}, fetched_at)


def test_point_column_split():
    c = _wind()
    assert "wx.wind_speed_100m.d1.onshore.NI_EastFrisia" in set(c.series_id)
    assert "wx.temperature_2m.d2.onshore.NI_EastFrisia" in set(c.series_id)
    assert c.series_id.nunique() == 20


def test_previous_day1_known_at_rule():
    c = _wind().set_index(["series_id", "valid_time"])
    sid = "wx.wind_speed_100m.d1.onshore.NI_EastFrisia"
    v14 = pd.Timestamp("2026-12-27 14:00", tz="Europe/Berlin").tz_convert("UTC")
    assert c.loc[(sid, v14), "known_at"] == pd.Timestamp("2026-12-26 18:00", tz="Europe/Berlin")   # = deadline
    assert c.loc[(sid, v14 + pd.Timedelta("1h")), "known_at"] == pd.Timestamp("2026-12-26 19:00", tz="Europe/Berlin")


def test_live_fetch_known_at_is_fetch_time_when_earlier():
    fetched = pd.Timestamp("2026-12-26 09:00", tz="UTC")
    c = _wind(fetched)
    assert c.known_at.max() == fetched


def test_temp_blend_population_weighted():
    raw = pd.read_parquet(FX / "temp_dayahead.parquet")
    c = clean.to_clean("temp_dayahead", raw, {"source": "openmeteo"}, LATE, pts=PTS_TEMP)
    d1 = c[c.series_id == "wx.temperature_2m.d1.pop8"].set_index("valid_time").value
    w = PTS_TEMP.set_index("name").weight
    exp = sum(raw[f"temperature_2m_previous_day1|{n}"] * w[n] for n in w.index) / w.sum()
    assert np.allclose(d1.to_numpy(), exp.to_numpy())


def test_temp_blend_needs_six_cities():
    raw = pd.read_parquet(FX / "temp_dayahead.parquet").copy()
    for n in PTS_TEMP.name[:3]:
        raw[f"temperature_2m_previous_day1|{n}"] = np.nan
    c = clean.to_clean("temp_dayahead", raw, {"source": "openmeteo"}, LATE, pts=PTS_TEMP)
    assert "wx.temperature_2m.d1.pop8" not in set(c.series_id)     # 5 of 8 cities → NaN → dropped


@pytest.mark.lake
def test_temp_long_matches_legacy_rows_in_silver():
    raw = pd.read_parquet(FX / "temp_long.parquet")
    c = clean.to_clean("temp_long", raw, {"source": "openmeteo"}, LATE, pts=PTS_TEMP).set_index("valid_time").value
    from pipeline.lake import store
    t = store.read_table("weather_temp", filters=[("series_id", "=", "wx.temperature_2m.pop8"), ("source", "=", "legacy")])
    leg = t.sort_values("known_at").drop_duplicates("valid_time", keep="last").set_index("valid_time").value
    both = pd.concat([c, leg], axis=1, join="inner").dropna()
    assert len(both) == 24
    # legacy was fetched 2026-12-28 09:40, the fixture later: the API revises its most recent hours, so only the
    # settled first half of the day must agree exactly (this pins the blend formula, not the data vintage)
    assert (both.iloc[:12, 0] - both.iloc[:12, 1]).abs().max() < 1e-6
