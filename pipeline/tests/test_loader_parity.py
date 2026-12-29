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


def _equal(got, want):
    if isinstance(want, pd.Series):
        pd.testing.assert_series_equal(got, want, check_exact=True, check_freq=False)
    else:
        pd.testing.assert_frame_equal(got, want, check_exact=True, check_freq=False)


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
