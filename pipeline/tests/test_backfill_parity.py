"""Against the real local lake (pytest -m lake): silver's backfilled rows reproduce every legacy file exactly.
(Live ingest adds newer revisions afterwards, so only source='legacy' rows are compared.)"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.lake import export_legacy, paths

pytestmark = pytest.mark.lake
# reference = the original legacy files; after the bridge has overwritten data/long, point this at the backup
REF = Path(os.environ.get("LEGACY_REF", paths.LEGACY))


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("export")
    return out, export_legacy.export(out_dir=out, sources=["legacy"])


def _read(p):
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, index_col=0)


@pytest.mark.parametrize("name", [*export_legacy.SIMPLE, *export_legacy.CAPACITY, *export_legacy.MULTI, *export_legacy.WEATHER])
def test_silver_reproduces_legacy_file(exported, name):
    out, _ = exported
    a, b = _read(REF / name), _read(out / name)
    a.index, b.index = a.index.astype(str), b.index.astype(str)
    missing_cols = set(a.columns) - set(b.columns)
    assert not missing_cols, f"{name}: columns missing in export (consumers index them): {sorted(missing_cols)[:3]}"
    missing = a.index.difference(b.index)       # all-NaN rows too: consumers rely on the regular grid (wind did)
    assert missing.empty, f"{name}: {len(missing)} legacy rows missing in export, e.g. {list(missing[:2])}"
    common = a.index
    cols = [c for c in a.columns if a[c].notna().any()]
    diff = np.nanmax(np.abs(a.loc[common, cols].to_numpy(dtype=float) - b.loc[common, cols].to_numpy(dtype=float)))
    assert diff == 0 or np.isnan(diff), f"{name}: max |Δ| = {diff}"
