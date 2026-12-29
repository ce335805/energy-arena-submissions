"""Against the real local lake (pytest -m lake): silver reproduces every legacy file exactly."""
import numpy as np
import pandas as pd
import pytest

from pipeline.lake import export_legacy, paths

pytestmark = pytest.mark.lake


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("export")
    return out, export_legacy.export(out_dir=out)


def _read(p):
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, index_col=0)


@pytest.mark.parametrize("name", [*export_legacy.SIMPLE, *export_legacy.CAPACITY, *export_legacy.MULTI, *export_legacy.WEATHER])
def test_silver_reproduces_legacy_file(exported, name):
    out, _ = exported
    a, b = _read(paths.LEGACY / name), _read(out / name)
    a.index, b.index = a.index.astype(str), b.index.astype(str)
    a = a.dropna(how="all")
    common = a.index.intersection(b.index)
    assert len(common) == len(a), f"{name}: {len(a) - len(common)} legacy rows missing in silver"
    cols = [c for c in a.columns if a[c].notna().any()]
    diff = np.nanmax(np.abs(a.loc[common, cols].to_numpy(dtype=float) - b.loc[common, cols].to_numpy(dtype=float)))
    assert diff == 0 or np.isnan(diff), f"{name}: max |Δ| = {diff}"
