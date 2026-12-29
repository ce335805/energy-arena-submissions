"""Information sets: what a forecast for target day D may use, from challenges.yaml ("D-1 18:00" style, Berlin)."""
from __future__ import annotations
import re
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from . import challenges

SPEC = re.compile(r"^D-(?P<k>\d+) (?P<h>\d\d):(?P<m>\d\d)$")


@dataclass(frozen=True)
class InfoSet:
    challenge_id: str
    D: date
    deadline: pd.Timestamp          # UTC
    history_until: pd.Timestamp     # UTC; actuals with valid_time < history_until
    weather_cutoff: pd.Timestamp    # UTC; forecasts issued (known_at) ≤ weather_cutoff


def at(spec: str, D: date) -> pd.Timestamp:
    """'D-1 18:00' → UTC timestamp (24:00 = midnight at the end of that day). DST-correct."""
    m = SPEC.match(spec)
    if not m:
        raise ValueError(f"bad time spec '{spec}'")
    day = D - timedelta(days=int(m["k"]))
    h = int(m["h"])
    if h == 24:
        day, h = day + timedelta(days=1), 0
    return pd.Timestamp(day.year, day.month, day.day, h, int(m["m"]), tz=challenges.TZ).tz_convert("UTC")


def infoset(challenge_id: str, D: date) -> InfoSet:
    c = challenges.get(challenge_id)
    return InfoSet(str(challenge_id), D, at(c["deadline"], D), at(c["history_until"], D), at(c["weather_cutoff"], D))
