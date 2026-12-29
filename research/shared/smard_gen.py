"""
SMARD (Bundesnetzagentur) generation series = the Arena's public ground truth for the DE_LU generation challenges,
MW, quarter-hourly, from the data lake (silver series <name>.actual.smard; ingest: pipeline/lake/ingest/smard.py).

    wind onshore  1004067   (challenge 6)      wind offshore 1001225   (challenge 64)      solar 1004068 (challenge 4)

`refresh` is accepted for compatibility and ignored.
"""
from __future__ import annotations
import pandas as pd
from . import lakeio

MODULES = {"wind_onshore": 1004067, "wind_offshore": 1001225, "solar": 1004068}


def series(name: str, refresh: bool = False) -> pd.Series:
    if name not in MODULES:
        raise KeyError(name)
    return lakeio.series(f"{name}.actual.smard").rename(name)
