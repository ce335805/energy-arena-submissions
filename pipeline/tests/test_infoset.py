from datetime import date

import pandas as pd

from pipeline import infoset


def test_infoset_load_2026_12_29():
    i = infoset.infoset("20", date(2026, 12, 29))
    assert i.deadline == pd.Timestamp("2026-12-28 17:00", tz="UTC")
    assert i.history_until == pd.Timestamp("2026-12-27 23:00", tz="UTC")          # 2026-12-28 00:00 Berlin
    assert i.weather_cutoff == i.deadline


def test_infoset_price_weather_cutoff_10_local():
    i = infoset.infoset("2", date(2026, 12, 29))
    assert i.deadline == pd.Timestamp("2026-12-28 11:00", tz="UTC")
    assert i.weather_cutoff == pd.Timestamp("2026-12-28 09:00", tz="UTC")
    assert i.history_until == pd.Timestamp("2026-12-28 23:00", tz="UTC")          # end of D−1 (Berlin)


def test_infoset_deadline_across_dst_change():
    i = infoset.infoset("20", date(2027, 3, 29))
    assert i.deadline == pd.Timestamp("2027-03-28 16:00", tz="UTC")               # CEST on D−1


def test_unknown_challenge_raises():
    import pytest
    with pytest.raises(KeyError):
        infoset.infoset("22", date(2026, 12, 29))
