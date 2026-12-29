import pandas as pd

from pipeline import arenalib as A


def _cached_series(tmp_path):
    p = tmp_path / "x.csv"
    pd.Series([1.0, 2.0], index=pd.date_range("2026-12-01", periods=2, freq="h", tz="UTC"), name="x").to_csv(p)
    return p


def test_update_series_skips_download_when_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("PIPELINE_NO_DOWNLOAD", "1")
    called = []
    s = A.update_series(_cached_series(tmp_path), lambda a, b: called.append(1))
    assert called == [] and len(s) == 2


def test_update_parquet_skips_download_when_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("PIPELINE_NO_DOWNLOAD", "1")
    p = tmp_path / "w.parquet"
    pd.DataFrame({"a": [1.0]}, index=pd.date_range("2026-12-01", periods=1, tz="UTC")).to_parquet(p)
    called = []
    d = A.update_parquet(p, lambda s, e: called.append(1), pd.Timestamp("2026-12-02").date())
    assert called == [] and len(d) == 1


def test_downloads_enabled_by_default(monkeypatch):
    monkeypatch.delenv("PIPELINE_NO_DOWNLOAD", raising=False)
    assert A.downloads_enabled()
