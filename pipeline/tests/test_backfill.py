import os

import numpy as np
import pandas as pd

from pipeline.lake import asof, backfill, store

MTIME = pd.Timestamp("2026-12-28 09:00", tz="UTC")


def _legacy(tmp_path):
    d = tmp_path / "legacy"
    d.mkdir()
    vt = pd.date_range("2026-12-01", periods=3 * 96, freq="15min", tz="UTC")
    pd.Series(np.arange(len(vt), dtype=float) + 40_000, index=vt, name="load_entsoe").to_csv(d / "load_entsoe.csv")
    pd.DataFrame({"gas_ttf": [30.0, 31.0], "co2": [70.0, np.nan]},
                 index=pd.Index(["2026-12-01", "2026-12-02"])).to_csv(d / "fuel_yahoo.csv")
    pd.Series({2025: 100_000.0, 2026: 110_000.0}, name="capacity_mw").to_csv(d / "solar_capacity_entsoe.csv")
    for f in d.iterdir():
        os.utime(f, (MTIME.timestamp(), MTIME.timestamp()))
    return d


def test_legacy_import_roundtrip(lake, tmp_path):
    d = _legacy(tmp_path)
    summary = backfill.import_legacy(legacy_dir=d, dry_run=False)
    assert set(summary.file) == {"load_entsoe.csv", "fuel_yahoo.csv", "solar_capacity_entsoe.csv"}
    s = asof.series("load.actual.entsoe", "2026-12-01", "2026-12-04")
    csv = pd.read_csv(d / "load_entsoe.csv", index_col=0).iloc[:, 0]
    assert len(s) == 288 and np.allclose(s.to_numpy(), csv.to_numpy())
    assert len(asof.series("fuel.co2", "2026-11-30", "2026-12-03")) == 1             # NaN close not imported
    cap = asof.series("solar.capacity.entsoe", "2024-12-31", "2027-01-01")
    assert cap.index[0] == pd.Timestamp("2025-01-01", tz="Europe/Berlin").tz_convert("UTC")


def test_legacy_known_at_never_after_file_mtime(lake, tmp_path):
    backfill.import_legacy(legacy_dir=_legacy(tmp_path), dry_run=False)
    t = store.read_table("power")
    assert (t.known_at <= MTIME).all()
    early = t[t.valid_time == pd.Timestamp("2026-12-01 00:00", tz="UTC")]
    assert early.known_at.iloc[0] == pd.Timestamp("2026-12-01 01:00", tz="UTC")        # load: valid + 1 h


def test_legacy_import_is_idempotent_and_dry_run_writes_nothing(lake, tmp_path):
    d = _legacy(tmp_path)
    dry = backfill.import_legacy(legacy_dir=d, dry_run=True)
    assert store.read_table("power").empty and dry.rows.sum() > 0
    first = backfill.import_legacy(legacy_dir=d, dry_run=False)
    again = backfill.import_legacy(legacy_dir=d, dry_run=False)
    assert first.added.sum() > 0 and again.added.sum() == 0
