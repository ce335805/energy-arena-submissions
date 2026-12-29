import json
from pathlib import Path

import pandas as pd
import pytest

from pipeline.lake.clean import entsoe as clean

FX = Path(__file__).parent / "fixtures" / "entsoe"
FETCHED = pd.Timestamp("2026-12-29 09:00", tz="UTC")


def _fx(name):
    return pd.read_parquet(FX / f"{name}.parquet"), json.loads((FX / f"{name}.json").read_text()) | {"source": "entsoe"}


def test_load_actual_to_clean_utc_15min():
    raw, meta = _fx("load_actual")
    c = clean.to_clean("load_actual", raw, meta, FETCHED)
    assert set(c.series_id) == {"load.actual.entsoe"} and len(c) == 96
    assert str(c.valid_time.dt.tz) == "UTC"
    assert (c.valid_time.diff().dropna() == pd.Timedelta("15min")).all()
    assert (c.known_at == FETCHED).all() and set(c.source) == {"entsoe"}
    assert c.value.between(20_000, 100_000).all()


def test_price_kept_at_native_resolution():
    raw, meta = _fx("price_da_DE_LU")
    c = clean.to_clean("price_da_DE_LU", raw, meta, FETCHED)
    assert set(c.series_id) == {"price.da.DE_LU"} and len(c) == len(raw)
    assert c.valid_time.diff().dropna().min() == pd.Timedelta("15min")


def test_solar_and_tso_forecast_series_ids():
    assert set(clean.to_clean("solar_actual", *_fx("solar_actual"), FETCHED).series_id) == {"solar.actual.entsoe"}
    assert set(clean.to_clean("wind_onshore_forecast_tso", *_fx("wind_onshore_forecast_tso"), FETCHED).series_id) == {"wind_onshore.forecast.tso"}


def test_capacity_valid_at_year_start():
    c = clean.to_clean("capacity_solar", *_fx("capacity_solar"), FETCHED)
    assert c.series_id.tolist() == ["solar.capacity.entsoe"]
    assert c.valid_time.iloc[0] == pd.Timestamp("2026-01-01", tz="Europe/Berlin").tz_convert("UTC")


def test_outage_known_at_is_publication_time():
    raw, meta = _fx("outages_DE_LU")
    c = clean.to_clean("outages_DE_LU", raw, meta, FETCHED)
    assert len(c) == len(raw) and set(c.zone) == {"DE_LU"}
    assert (c.known_at == raw["created"].reset_index(drop=True)).all()
    assert c.available_mw.dtype == "float64" and c.event_id.notna().all()


def test_unknown_dataset_raises():
    with pytest.raises(KeyError):
        clean.to_clean("nope", pd.DataFrame(), {}, FETCHED)


@pytest.mark.network
def test_live_load_actual_smoke():
    from datetime import date, timedelta
    from pipeline.lake.ingest import entsoe
    raw, meta = entsoe.fetch("load_actual", date.today() - timedelta(days=3), date.today() - timedelta(days=2))
    assert len(clean.to_clean("load_actual", raw, meta | {"source": "entsoe"}, FETCHED)) >= 92
