"""
Market covariates for the day-ahead price models (research/price), from the data lake (silver, latest values;
ingest: pipeline/lake/ingest/{yahoo,energycharts,entsoe}.py):

  fuel()               daily closes: TTF gas front month (Yahoo 'TTF=F', €/MWh) and CO₂ (Yahoo 'CO2.L' =
                       WisdomTree Carbon ETC, tracks EUA futures, €/t); index = trading date
  neighbour_prices()   day-ahead prices of the coupled neighbours (Energy-Charts), €/MWh, hourly, UTC
  outages(zone)        ENTSO-E unavailability of generation units (REMIT, 15.1.A–D), every message version with
                       its publication time ('created')

Leakage rules are applied in research/price/common.py (what is known at the 12:00 D−1 auction deadline).
`refresh` is accepted for compatibility and ignored.
"""
from __future__ import annotations
import pandas as pd
from . import lakeio

START = pd.Timestamp("2024-02-01", tz="Europe/Berlin")
NEIGHBOURS = ["FR", "NL", "BE", "AT", "CH", "CZ", "PL", "DK_1", "NO_2"]
YAHOO = {"gas_ttf": "TTF=F", "co2": "CO2.L"}


def fuel(refresh: bool = False) -> pd.DataFrame:
    return lakeio.daily_fuel()


def neighbour_prices(refresh: bool = False) -> pd.DataFrame:
    """Neighbour day-ahead prices (Fraunhofer ISE Energy-Charts, CC BY 4.0), hourly means, UTC index."""
    return lakeio.wide({z: f"price.da.{z}" for z in NEIGHBOURS})


def outages(zone: str) -> pd.DataFrame:
    return lakeio.outages(zone).drop_duplicates(["mrid", "revision", "start", "end", "avail_qty"])
