"""Challenge configuration (challenges.yaml) and local-day slot helpers."""
from __future__ import annotations
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

TZ = "Europe/Berlin"


@lru_cache(maxsize=1)
def all_challenges() -> dict[str, dict]:
    return {str(k): v for k, v in yaml.safe_load(Path(__file__).with_name("challenges.yaml").read_text()).items()}


def get(challenge_id: str) -> dict:
    c = all_challenges().get(str(challenge_id))
    if c is None:
        raise KeyError(f"challenge {challenge_id} is not configured (challenges.yaml)")
    return c


def slots(D: date) -> pd.DatetimeIndex:
    """UTC start times of the quarter-hours of local day D: 96, or 92 / 100 on DST change days."""
    a = pd.Timestamp(D, tz=TZ)
    b = pd.Timestamp(D + timedelta(days=1), tz=TZ)
    return pd.date_range(a, b, freq="15min", inclusive="left").tz_convert("UTC")
