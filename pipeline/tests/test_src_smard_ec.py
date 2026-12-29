from pathlib import Path

import pandas as pd

from pipeline.lake.clean import smard as clean_smard
from pipeline.lake.ingest import smard

FX = Path(__file__).parent / "fixtures"
FETCHED = pd.Timestamp("2026-12-29 09:00", tz="UTC")


def _smard_raw():
    return smard.parse_response((FX / "smard" / "wind_onshore_actual.csv.txt").read_text())


def test_smard_quarterhour_timestamps_are_interval_start():
    c = clean_smard.to_clean("wind_onshore_actual", _smard_raw(), {"source": "smard"}, FETCHED)
    assert set(c.series_id) == {"wind_onshore.actual.smard"} and len(c) == 96
    assert c.valid_time.iloc[0] == pd.Timestamp("2026-12-26 00:00", tz="Europe/Berlin").tz_convert("UTC")
    assert (c.valid_time.diff().dropna() == pd.Timedelta("15min")).all()


def test_smard_mwh_per_quarterhour_converted_to_mw():
    c = clean_smard.to_clean("wind_onshore_actual", _smard_raw(), {"source": "smard"}, FETCHED)
    assert abs(c.value.iloc[0] - 2785.64 * 4) < 1e-6        # "2,785.64" MWh per quarter-hour → MW


def test_smard_autumn_dst_repeated_hour_is_disambiguated():
    lines = ["Start date;End date;Wind onshore [MWh] Original resolutions"]
    for hh, mm in [(1, 45), (2, 0), (2, 15), (2, 30), (2, 45), (2, 0), (2, 15), (2, 30), (2, 45), (3, 0)]:
        ap = "AM"
        lines.append(f"Oct 31, 2027 {hh}:{mm:02d} {ap};x;1,000.00")
    raw = smard.parse_response("\n".join(lines) + "\n")
    c = clean_smard.to_clean("wind_onshore_actual", raw, {"source": "smard"}, FETCHED)
    assert c.valid_time.is_unique and len(c) == 10
    assert (c.valid_time.diff().dropna() == pd.Timedelta("15min")).all()


def test_smard_missing_dash_values_dropped():
    raw = smard.parse_response("Start date;End date;X\nDec 26, 2026 12:00 AM;x;-\nDec 26, 2026 12:15 AM;x;5.00\n")
    c = clean_smard.to_clean("solar_actual", raw, {"source": "smard"}, FETCHED)
    assert c.value.tolist() == [20.0] and set(c.series_id) == {"solar.actual.smard"}


# ── Energy-Charts ─────────────────────────────────────────────────────────────────────────────────────────
import json

import pytest

from pipeline.lake.clean import energycharts as clean_ec
from pipeline.lake.ingest import energycharts


def _ec_raw(zone):
    return energycharts.parse_response(json.loads((FX / "energycharts" / f"price_{zone}.json").read_text()))


needs_ec_fixtures = pytest.mark.skipif(not (FX / "energycharts" / "price_DE-LU.json").exists(),
                                       reason="Energy-Charts fixtures not captured yet (API unreachable 2026-12-29)")


@needs_ec_fixtures
def test_energycharts_de_price_matches_entsoe_fixture():
    from pipeline.lake.clean import entsoe as clean_entsoe
    ec = clean_ec.to_clean("price_da_DE_LU", _ec_raw("DE-LU"), {"source": "energycharts"}, FETCHED).set_index("valid_time").value
    raw = pd.read_parquet(FX / "entsoe" / "price_da_DE_LU.parquet")
    en = clean_entsoe.to_clean("price_da_DE_LU", raw, {"source": "entsoe"}, FETCHED).set_index("valid_time").value
    both = pd.concat([ec, en], axis=1, join="inner")
    assert len(both) >= 90 and (both.iloc[:, 0] - both.iloc[:, 1]).abs().max() < 1e-6


@needs_ec_fixtures
def test_energycharts_neighbour_is_hourly_mean():
    c = clean_ec.to_clean("price_da_FR", _ec_raw("FR"), {"source": "energycharts"}, FETCHED)
    assert set(c.series_id) == {"price.da.FR"}
    assert (c.valid_time.dt.minute == 0).all() and c.valid_time.is_unique


def test_every_neighbour_dataset_has_catalog_series():
    from pipeline.lake import catalog
    for ds in energycharts.DATASETS:
        assert catalog.produced_by("energycharts", ds), ds
