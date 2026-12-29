"""
Helpers for the sequence models (10+): turn the day × 96 matrices back into ONE quarter-hour series.

    y[t],  t = 96·i + k   (day index i in F["days"], slot k)

Because shared/data.py maps DST days onto 96 slots, this "wall-clock" series is perfectly regular,
which is exactly what sequence models want (no gaps, constant step).

Information set at the deadline for target day D (index i):
    context  = y[: 96·(i−1)]            everything up to and including day D−2
    horizon  = 192 steps                 day D−1 (unknown, in progress) + day D
    forecast = last 96 of the 192        we are only scored on day D

             ... D−3 | D−2 ║ D−1 | D
    context ─────────────▶ ║◀── horizon h = 192 ──▶
                                       └ scored ┘
"""
from __future__ import annotations
import numpy as np, pandas as pd

H = 192          # forecast horizon in quarter-hours (D−1 and D)


def flat(M) -> np.ndarray:
    """day × 96 matrix (DataFrame or array) → 1-D quarter-hour series."""
    return np.asarray(M, dtype=float).reshape(-1)


def broadcast_daily(v) -> np.ndarray:
    """per-day value (n,) → per-slot series (n·96,), constant within each day."""
    return np.repeat(np.asarray(v, dtype=float), 96)


def covariates(F: dict) -> dict[str, np.ndarray]:
    """Known-future covariates as quarter-hour series (all known for D at the deadline;
    weather = actual temperature, the same 'oracle' as models 03–09)."""
    cal = F["calendar"]
    slot = np.tile(np.arange(96), len(F["days"]))
    wd = cal[["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]].values.argmax(1)
    return {
        "hdd": flat(F["weather"]),
        "dark": flat(F["daylight"]),
        "holiday": broadcast_daily(cal.pub_D),          # population share with a public holiday
        "holiday_near": broadcast_daily(cal.pub_prev + cal.pub_next),
        "school": broadcast_daily(cal.school),
        "dec24_31": broadcast_daily(cal.dec24 + cal.dec31),
        "weekend": broadcast_daily(wd >= 5),
        "tod_sin": np.sin(2 * np.pi * slot / 96), "tod_cos": np.cos(2 * np.pi * slot / 96),
    }


def cut(i: int) -> tuple[int, int]:
    """(end of context, end of horizon) as positions in the flat series for target day index i."""
    end = 96 * (i - 1)
    return end, end + H


def timestamps(F: dict) -> pd.DatetimeIndex:
    """Regular 15-min wall-clock timestamps (naive) for the flat series; DST ignored on purpose."""
    return pd.date_range(F["days"][0], periods=96 * len(F["days"]), freq="15min")
