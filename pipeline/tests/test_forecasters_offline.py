"""The lake ingest is the only code that downloads data: forecasters and their helpers read silver only."""
import pytest

from pipeline.lake import paths

FORBIDDEN = ["requests", "urllib", "EntsoePandasClient", "_client(", "update_series", "update_parquet", "data/long",
             '"long"', "A.LONG", "PIPELINE_NO_DOWNLOAD", "downloads_enabled", "_download", "energy-charts"]
FILES = ["pipeline/forecasters/load.py", "pipeline/forecasters/solar.py", "pipeline/forecasters/wind.py",
         "pipeline/forecasters/price.py", "pipeline/arenalib.py", "pipeline/daily.py",
         "research/shared/entsoe_data.py", "research/shared/history.py", "research/shared/market_data.py",
         "research/shared/smard_gen.py", "research/shared/weather_forecast.py", "research/shared/own_load.py"]


@pytest.mark.parametrize("f", FILES)
def test_forecaster_modules_have_no_network_or_legacy_paths(f):
    src = (paths.ROOT / f).read_text()
    hits = [w for w in FORBIDDEN if w in src]
    assert not hits, f"{f} still contains {hits}"
