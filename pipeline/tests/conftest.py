import pytest


@pytest.fixture
def lake(tmp_path, monkeypatch):
    """An empty, isolated data lake: every pipeline.lake path resolves below tmp_path."""
    monkeypatch.setenv("LAKE_ROOT", str(tmp_path))
    return tmp_path
