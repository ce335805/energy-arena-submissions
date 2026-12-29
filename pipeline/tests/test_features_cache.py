from datetime import date

import pandas as pd

from pipeline import features

D = date(2026, 12, 30)


def _builder(target, D):
    _builder.calls += 1
    return pd.DataFrame({"x": [1.0, 2.0]}, index=pd.date_range("2026-12-30", periods=2, freq="h", tz="UTC"))
_builder.calls = 0


def test_cache_hit_returns_same_frame(lake):
    v = features.version_of(_builder, {"wd": 1})
    a = features.get("solar", D, _builder, v, data_stamp="s1")
    b = features.get("solar", D, _builder, v, data_stamp="s1")
    pd.testing.assert_frame_equal(a, b)
    assert _builder.calls == 1


def test_changed_builder_source_changes_version():
    def f1(t, D): return 1
    def f2(t, D): return 2
    assert features.version_of(f1, {}) != features.version_of(f2, {})
    assert features.version_of(f1, {"a": 1}) != features.version_of(f1, {"a": 2})
    assert features.version_of(f1, {"a": 1}) == features.version_of(f1, {"a": 1}) and len(features.version_of(f1, {})) == 12


def test_gc_keeps_latest_versions(lake):
    for i, v in enumerate(["v1", "v2", "v3"]):
        features.get("solar", D, _builder, v, data_stamp="s1")
    features.gc(keep=2)
    assert sorted(features.versions("solar")) == ["v2", "v3"]
