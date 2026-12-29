import json
from datetime import date

import pytest

from pipeline import model_registry as reg


def _save(tmp_path, until, w="w"):
    f = tmp_path / f"head_{until}.pt"; f.write_text(w)
    return reg.save("solar", "solar_10a", until, {"head.pt": f}, {"seeds": [0, 1, 2], "wd": 0.01}, {"val_rmse": 1.0})


def test_load_never_returns_artifact_trained_on_future(lake, tmp_path):
    _save(tmp_path, date(2026, 12, 20), "old")
    _save(tmp_path, date(2026, 12, 27), "new")
    a = reg.load("solar", "solar_10a", as_of=date(2026, 12, 28))           # needs trained_until < D − 1 = 12-27
    assert a.trained_until == date(2026, 12, 20) and a.files["head.pt"].read_text() == "old"
    assert reg.load("solar", "solar_10a", as_of=date(2026, 12, 29)).trained_until == date(2026, 12, 27)
    with pytest.raises(LookupError):
        reg.load("solar", "solar_10a", as_of=date(2026, 12, 21))


def test_artifact_config_has_git_commit(lake, tmp_path):
    p = _save(tmp_path, date(2026, 12, 20))
    c = json.loads((p / "config.json").read_text())
    assert len(c["git_commit"]) >= 7 and c["seeds"] == [0, 1, 2] and c["trained_until"] == "2026-12-20"
    assert "feature_version" in c and json.loads((p / "metrics.json").read_text()) == {"val_rmse": 1.0}
    assert (p / "head.pt").exists()                                       # files are copied in, not referenced
