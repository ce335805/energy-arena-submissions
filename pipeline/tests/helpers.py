import numpy as np
import pandas as pd


def ts_rows(series="load.actual.entsoe", start="2026-12-01", n=96, freq="15min", values=None,
            known_at=None, source="entsoe"):
    vt = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    if known_at is not None:
        known_at = pd.Timestamp(known_at)
        known_at = known_at.tz_localize("UTC") if known_at.tz is None else known_at
    return pd.DataFrame({
        "series_id": series,
        "valid_time": vt,
        "value": np.arange(n, dtype=float) if values is None else values,
        "known_at": vt + pd.Timedelta("1h") if known_at is None else known_at,
        "source": source,
        "ingested_at": pd.Timestamp("2026-12-29", tz="UTC"),
    })
