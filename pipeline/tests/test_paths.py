from pipeline.lake import paths


def test_lake_root_override(lake):
    assert paths.lake() == lake
    assert paths.bronze() == lake / "bronze"
    assert paths.silver() == lake / "silver"
    assert paths.reference() == lake / "silver" / "reference"
    assert paths.gold() == lake / "gold"
    assert paths.models() == lake / "models"
    assert paths.cache() == lake / "cache"


def test_default_root_is_repo_data(monkeypatch):
    monkeypatch.delenv("LAKE_ROOT", raising=False)
    assert paths.lake() == paths.ROOT / "data"
    assert (paths.ROOT / "pipeline" / "lake" / "paths.py").exists()
