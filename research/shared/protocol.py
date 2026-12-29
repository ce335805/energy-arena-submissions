"""
Common evaluation protocol for the long-history models (05+):
  TEST        28 days 2026-11-13 .. 12-10   (same window as models 01–05)
  BLOCKS      4 validation blocks × 28 days (Xmas/NY, spring, summer, autumn) used to choose hyper-parameters
  val_long    pooled RMSE over the 4 blocks
Every forecaster is built by a factory `make()` so each block gets a fresh model state.
"""
from __future__ import annotations
from datetime import date, timedelta
import numpy as np
from . import features
from .backtest import rmse, walk_forward

TEST = [date(2026, 11, 13) + timedelta(days=i) for i in range(28)]
BLOCKS = {"Xmas/NY": date(2025, 12, 15), "spring": date(2026, 3, 2),
          "summer": date(2026, 6, 1), "autumn": date(2026, 10, 16)}


def block_days(d0: date) -> list[date]:
    return [d0 + timedelta(days=i) for i in range(28)]


def load_features():
    """(F, Yd): feature dict from shared.features and the day×96 load matrix indexed by python dates."""
    F = features.build()
    Yd = F["Y"].copy(); Yd.index = Yd.index.date
    return F, Yd


def score(make, Yd, days) -> float:
    res = walk_forward(make(), Yd, days)
    return rmse((res.forecast - res.actual).to_numpy())


def val_long(make, Yd) -> tuple[float, dict]:
    per = {b: score(make, Yd, block_days(d0)) for b, d0 in BLOCKS.items()}
    return float(np.sqrt(np.mean(np.square(list(per.values()))))), per


def holiday_affected(F, lags=(0, 7)) -> set:
    """Days whose own calendar, or that of the reference day D−lag, involves a holiday (incl. day before/after, Dec 24/31).
    Models built on Y[D−7] are structurally wrong there; use this to evaluate them on 'normal' days."""
    cal = F["calendar"]
    hol = ((cal.pub_D + cal.pub_prev + cal.pub_next) > 0) | (cal.dec24 + cal.dec31 > 0)
    bad = set()
    for lag in lags:
        shifted = hol.shift(lag).fillna(False).astype(bool)
        bad |= {d.date() for d in cal.index[shifted.values]}
    return bad


def val_long_clean(make, Yd, exclude: set) -> tuple[float, dict]:
    """Like val_long but only on days not in `exclude`."""
    per = {b: score(make, Yd, [d for d in block_days(d0) if d not in exclude]) for b, d0 in BLOCKS.items()}
    return float(np.sqrt(np.mean(np.square(list(per.values()))))), per
