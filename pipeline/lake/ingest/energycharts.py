"""Fraunhofer ISE Energy-Charts day-ahead prices (CC BY 4.0; same auction results as ENTSO-E).
One dataset per bidding zone; raw frame = the JSON arrays (unix_seconds, price)."""
from __future__ import annotations
import time
from datetime import date

import pandas as pd
import requests

from .. import env

URL = "https://api.energy-charts.info/price"
BZN = {"DE_LU": "DE-LU", "FR": "FR", "NL": "NL", "BE": "BE", "AT": "AT", "CH": "CH", "CZ": "CZ", "PL": "PL",
       "DK_1": "DK1", "NO_2": "NO2"}
DATASETS = {f"price_da_{z}": {"window": (3, 2)} for z in BZN}


def parse_response(j: dict) -> pd.DataFrame:
    return pd.DataFrame({"unix_seconds": j["unix_seconds"], "price": j["price"]})


def fetch(dataset: str, start: date, end: date) -> tuple[pd.DataFrame, dict]:
    zone = dataset.removeprefix("price_da_")
    params = {"bzn": BZN[zone], "start": start.isoformat(), "end": end.isoformat()}
    for attempt in range(3):
        try:
            r = requests.get(URL, params=params, timeout=(10, 150), headers={"User-Agent": env.USER_AGENT})
            r.raise_for_status()
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(20 * (attempt + 1))
    return parse_response(r.json()), {"url": URL, "params": params}
