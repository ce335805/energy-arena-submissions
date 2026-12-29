import os

import numpy as np
import pandas as pd

from pipeline.lake import backfill, export_legacy

MTIME = pd.Timestamp("2026-12-28 09:00", tz="UTC")


def _legacy(d):
    d.mkdir()
    vt = pd.date_range("2026-12-01", periods=96, freq="15min", tz="UTC")
    pd.Series(np.linspace(40_000, 50_000, 96), index=vt, name="load_entsoe").to_csv(d / "load_entsoe.csv")
    pd.Series(np.linspace(1, 2, 96), index=vt, name="temp_c").to_csv(d / "temperature_long.csv")
    h = pd.date_range("2026-12-01", periods=24, freq="h", tz="UTC")
    pd.DataFrame({"FR": np.arange(24.0), "NL": np.arange(24.0) + 1}, index=h).to_csv(d / "da_price_neighbours.csv")
    pd.DataFrame({"gas_ttf": [30.0, 31.0], "co2": [70.0, 71.0]}, index=["2026-12-01", "2026-12-02"]).to_csv(d / "fuel_yahoo.csv")
    pd.Series({2025: 100.0, 2026: 110.0}, name="capacity_mw").to_csv(d / "solar_capacity_entsoe.csv")
    w = pd.DataFrame({f"wind_speed_100m_previous_day{k}|NI_EastFrisia": np.arange(24.0) + k for k in (1, 2)}, index=h)
    w.to_parquet(d / "wind_onshore_weather_dayahead.parquet")
    for f in d.iterdir():
        os.utime(f, (MTIME.timestamp(), MTIME.timestamp()))
    return d


def _read_csv(p):
    return pd.read_csv(p, index_col=0)


def test_export_matches_legacy_schema(lake, tmp_path):
    src = _legacy(tmp_path / "legacy")
    backfill.import_legacy(legacy_dir=src, dry_run=False)
    out = tmp_path / "out"
    written = export_legacy.export(out_dir=out)
    names = {p.name for p in written}
    for f in ["load_entsoe.csv", "temperature_long.csv", "da_price_neighbours.csv", "fuel_yahoo.csv",
              "solar_capacity_entsoe.csv"]:
        assert f in names
        a, b = _read_csv(src / f), _read_csv(out / f)
        assert list(a.columns) == list(b.columns) and a.index.name == b.index.name, f
        assert list(a.index.astype(str)) == list(b.index.astype(str)), f
        assert np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True), f
    a = pd.read_parquet(src / "wind_onshore_weather_dayahead.parquet")
    b = pd.read_parquet(out / "wind_onshore_weather_dayahead.parquet")
    assert list(a.columns) == list(b[a.columns].columns) and a.index.equals(b.index)
    assert np.allclose(a.to_numpy(), b[a.columns].to_numpy())


def test_export_writes_atomically_and_skips_empty_series(lake, tmp_path):
    out = tmp_path / "out"
    assert export_legacy.export(out_dir=out) == []          # empty lake → nothing written, nothing clobbered


def test_export_keeps_all_nan_hours_on_regular_grid(lake, tmp_path):
    """Silver stores no NaN, but temperature_dayahead.csv consumers rely on the legacy hourly grid from 2021-01-01."""
    d = tmp_path / "legacy"; d.mkdir()
    h = pd.date_range("2021-01-01", periods=72, freq="h", tz="UTC")
    t = pd.DataFrame({"previous_day1": np.arange(72.0), "previous_day2": np.arange(72.0) + 1}, index=h)
    t.iloc[:30] = np.nan                                   # before the archive starts
    t.iloc[50:53] = np.nan                                 # interior gap
    t.to_csv(d / "temperature_dayahead.csv")
    backfill.import_legacy(legacy_dir=d, dry_run=False)
    out = tmp_path / "out"
    export_legacy.export(files=["temperature_dayahead.csv"], out_dir=out)
    b = _read_csv(out / "temperature_dayahead.csv")
    assert list(b.index.astype(str)) == list(t.index.astype(str))
    assert np.allclose(b.to_numpy(), t.to_numpy(), equal_nan=True)
