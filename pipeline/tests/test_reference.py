from datetime import date

import pandas as pd
import pytest

from pipeline.lake import reference


def test_reference_load_picks_latest_snapshot_not_after_as_of(lake):
    reference.save("weather_points_onshore", pd.DataFrame({"name": ["A"], "lat": [1.0], "lon": [2.0]}), date(2026, 1, 1))
    reference.save("weather_points_onshore", pd.DataFrame({"name": ["A", "B"], "lat": [1.0, 3.0], "lon": [2.0, 4.0]}), date(2026, 6, 1))
    assert len(reference.load("weather_points_onshore")) == 2
    assert len(reference.load("weather_points_onshore", as_of=date(2026, 3, 1))) == 1


def test_reference_missing_raises(lake):
    with pytest.raises(FileNotFoundError):
        reference.load("nothing")
    reference.save("x", pd.DataFrame({"a": [1]}), date(2026, 6, 1))
    with pytest.raises(FileNotFoundError):
        reference.load("x", as_of=date(2026, 1, 1))
