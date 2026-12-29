import json
from pathlib import Path

import pandas as pd

from pipeline.lake.clean import yahoo as clean
from pipeline.lake.ingest import yahoo

FX = Path(__file__).parent / "fixtures" / "yahoo"


def _raw():
    return yahoo.parse_response(json.loads((FX / "gas_ttf.json").read_text()))


def test_trading_date_is_valid_time_and_missing_close_dropped():
    c = clean.to_clean("gas_ttf", _raw(), {"source": "yahoo"}, pd.Timestamp("2027-06-01", tz="UTC"))
    assert set(c.series_id) == {"fuel.gas_ttf"} and len(c) == 3            # the open day has no close yet
    local = c.valid_time.dt.tz_convert("Europe/Berlin")
    assert (local.dt.hour == 0).all() and local.dt.date.is_unique


def test_fuel_known_at_is_after_close():
    c = clean.to_clean("gas_ttf", _raw(), {"source": "yahoo"}, pd.Timestamp("2027-06-01", tz="UTC"))
    close = c.valid_time.dt.tz_convert("Europe/Berlin") + pd.Timedelta("18h")      # ICE Endex TTF settles ~18:00
    assert (c.known_at >= close).all()


def test_every_yahoo_dataset_has_catalog_series():
    from pipeline.lake import catalog
    for ds in yahoo.DATASETS:
        assert catalog.produced_by("yahoo", ds), ds
