"""Parity gate of the lake migration: every research loader, now reading silver, returns exactly its golden snapshot
(taken from the bridge's CSVs before the migration, pipeline/tests/parity/snapshot.py). Reads the real lake.

    energy-arena-participate/.venv/bin/python -m pytest -m lake pipeline/tests/test_loader_parity.py
"""
import pickle

import pandas as pd
import pytest

from pipeline.lake import paths

pytestmark = pytest.mark.lake

GOLDEN = paths.ROOT / "data" / "cache" / "parity"


def _golden(key):
    p = GOLDEN / f"{key}.pkl"
    if not p.exists():
        pytest.skip(f"no golden {p.name} (run python -m pipeline.tests.parity.snapshot before migrating)")
    return pickle.loads(p.read_bytes())


# Normalisation: index, names, dtypes and NaN positions exact; values to 1e-13 relative, because the goldens went
# through CSV text and pandas' default float parser is not always round-trip exact (1-ulp differences, ~1e-15).
TOL = dict(check_exact=False, rtol=1e-13, atol=0.0, check_freq=False)


def _equal(got, want):
    if isinstance(want, pd.Series):
        pd.testing.assert_series_equal(got, want, **TOL)
    else:
        pd.testing.assert_frame_equal(got, want, **TOL)


@pytest.fixture(autouse=True)
def _no_legacy_dir(tmp_path, monkeypatch):
    """The old code paths read data/long; point them at an empty dir so a loader that still uses them fails."""
    from pipeline.tests.parity import snapshot
    from shared import history, market_data
    monkeypatch.setattr(history, "OUT", tmp_path / "long", raising=False)
    monkeypatch.setattr(market_data, "OUT", tmp_path / "long", raising=False)
    monkeypatch.setenv("PIPELINE_NO_DOWNLOAD", "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")            # any network access fails fast
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    return snapshot


def test_own_load_daily_matches_golden():
    from pipeline.tests.parity import snapshot
    _equal(snapshot.LOADERS["own_load.daily"](), _golden("own_load.daily"))


def _keys(task):
    import sys
    if str(paths.ROOT / "research") not in sys.path:
        sys.path.insert(0, str(paths.ROOT / "research"))
    from pipeline.tests.parity import snapshot
    return getattr(snapshot, task)


@pytest.mark.parametrize("key", _keys("TASK3"))
def test_loader_matches_golden(key):
    from pipeline.tests.parity import snapshot
    _equal(snapshot.LOADERS[key](), _golden(key))


@pytest.mark.parametrize("key", _keys("TASK4"))
def test_task4_loader_matches_golden(key):
    from pipeline.tests.parity import snapshot
    _equal(snapshot.LOADERS[key](), _golden(key))


@pytest.mark.parametrize("zone", ["DE_LU", "FR"])
def test_outages_cover_legacy_loader(zone):
    """Every row the old loader returned (month files + lake file, deduped) is in the lake with identical values;
    extra lake rows are only notices published after the newest one in the old files."""
    from shared import market_data
    key = ["mrid", "revision", "start", "end"]
    got = market_data.outages(zone)
    old = _golden(f"market_data.outages_legacy:{zone}")
    m = old.merge(got, on=key, how="left", suffixes=("", "_lake"), indicator=True)
    assert (m._merge == "both").all(), f"{(m._merge != 'both').sum()} legacy rows missing in the lake"
    for c in ["created", "docstatus", "plant_type", "production_resource_id", "nominal_power", "avail_qty"]:
        pd.testing.assert_series_equal(m[f"{c}_lake"], m[c], check_names=False, check_dtype=False)
    extra = got.merge(old[key], on=key, how="left", indicator=True).query("_merge == 'left_only'")
    n_old = old.groupby(["mrid", "revision"]).size()
    n_new = got.groupby(["mrid", "revision"]).size()
    notices = pd.MultiIndex.from_frame(extra[["mrid", "revision"]].drop_duplicates())
    assert notices.isin(n_old.index).all() and (n_new[notices] > n_old[notices]).all()


def test_unknown_weather_tag_raises():
    from shared import weather_forecast as wf
    with pytest.raises(KeyError, match="wind_onshore_dense"):
        wf.load_points_dayahead("wind_onshore_dense", {}, wf.WIND_VARS, wf.WIND_START)
