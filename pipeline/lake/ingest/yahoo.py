"""Yahoo Finance daily closes: Dutch TTF gas front month (EUR/MWh) and the WisdomTree Carbon ETC (tracks EUA futures).
Raw frame = timestamps + closes as returned."""
from __future__ import annotations
from datetime import date

import pandas as pd
import requests

from .. import env

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
TICKERS = {"gas_ttf": "TTF=F", "co2": "CO2.L"}
DATASETS = {name: {"window": (10, 1)} for name in TICKERS}


def parse_response(j: dict) -> pd.DataFrame:
    r = j["chart"]["result"][0]
    return pd.DataFrame({"timestamp": r["timestamp"], "close": r["indicators"]["quote"][0]["close"]})


def fetch(dataset: str, start: date, end: date) -> tuple[pd.DataFrame, dict]:
    days = max((end - start).days, 5)
    params = {"range": f"{days}d", "interval": "1d"}
    r = requests.get(URL.format(ticker=TICKERS[dataset]), params=params, timeout=(10, 60), headers={"User-Agent": env.USER_AGENT})
    r.raise_for_status()
    return parse_response(r.json()), {"url": URL.format(ticker=TICKERS[dataset]), "params": params}
