"""SMARD (Bundesnetzagentur) market data download, quarter-hourly, region DE-LU.
The raw frame is the response CSV as strings (local wall-clock times, MWh per quarter-hour)."""
from __future__ import annotations
import io
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from .. import env

URL = "https://www.smard.de/nip-download-manager/nip/download/market-data"
TZ = ZoneInfo("Europe/Berlin")
MODULES = {
    "load_actual": 5000410,           # Netzlast
    "load_forecast_tso": 6000411,     # TSO day-ahead load forecast (benchmark / fallback only)
    "solar_actual": 1004068,
    "wind_onshore_actual": 1004067,
    "wind_offshore_actual": 1001225,
}
DATASETS = {
    "load_actual": {"window": (3, 1)},
    "load_forecast_tso": {"window": (3, 2)},
    "solar_actual": {"window": (7, 1)},
    "wind_onshore_actual": {"window": (7, 1)},
    "wind_offshore_actual": {"window": (7, 1)},
}


def parse_response(text: str) -> pd.DataFrame:
    """SMARD CSV → frame of strings: start (local wall clock), value (as printed)."""
    d = pd.read_csv(io.StringIO(text.lstrip("\ufeff")), sep=";", dtype=str)
    return pd.DataFrame({"start": d.iloc[:, 0], "value": d.iloc[:, 2]})


def fetch(dataset: str, start: date, end: date) -> tuple[pd.DataFrame, dict]:
    a, b = datetime(start.year, start.month, start.day, tzinfo=TZ), datetime(end.year, end.month, end.day, tzinfo=TZ)
    body = {"request_form": [{"format": "CSV", "moduleIds": [MODULES[dataset]], "region": "DE-LU",
                              "timestamp_from": int(a.timestamp() * 1000), "timestamp_to": int(b.timestamp() * 1000),
                              "type": "discrete", "language": "en", "resolution": "quarterhour"}]}
    for attempt in range(3):
        try:
            r = requests.post(URL, json=body, timeout=(10, 180), headers={"User-Agent": env.USER_AGENT})
            r.raise_for_status()
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))
    return parse_response(r.content.decode("utf-8-sig")), {"url": URL, "params": body["request_form"][0]}
