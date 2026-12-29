"""Every forecast the pipeline makes (submitted or not): data/gold/forecasts/year=YYYY/part.parquet.

Rows: run_id, challenge_id, target, model_id, D, target_time (UTC), value, issued_at. Re-saving a (run_id, challenge)
replaces it. The own load forecast is also appended to silver (series forecast.load.own, known_at = issued_at), so
downstream models read it point-in-time like any other input.
"""
from __future__ import annotations
from datetime import date

import numpy as np
import pandas as pd

from . import challenges
from .lake import paths, store

COLUMNS = ["run_id", "challenge_id", "target", "model_id", "D", "target_time", "value", "issued_at"]


def _dir():
    return paths.gold() / "forecasts"


def read_all() -> pd.DataFrame:
    files = sorted(_dir().glob("year=*/part.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame(columns=COLUMNS)


def save_forecast(run_id: str, challenge_id: str, model_id: str, D: date, values, issued_at) -> None:
    values = np.asarray(values, dtype=float)
    t = challenges.slots(D)
    if len(values) != len(t):
        raise ValueError(f"{D} has {len(t)} quarter-hours (Europe/Berlin), got {len(values)} values")
    cid = str(challenge_id)
    issued_at = pd.Timestamp(issued_at).tz_convert("UTC")
    new = pd.DataFrame({"run_id": run_id, "challenge_id": cid, "target": challenges.get(cid)["target"],
                        "model_id": model_id, "D": D.isoformat(), "target_time": t, "value": values, "issued_at": issued_at})
    for year, part in new.groupby(new.target_time.dt.year):
        p = _dir() / f"year={year}" / "part.parquet"
        frames = [part]
        if p.exists():
            old = pd.read_parquet(p)
            old = old[~((old.run_id == run_id) & (old.challenge_id == cid) & (old.D == D.isoformat()))]
            if len(old):
                frames.insert(0, old)
        store.atomic_write_parquet(pd.concat(frames, ignore_index=True)[COLUMNS], p, None)
    if challenges.get(cid)["target"] == "load":
        store.append_timeseries("own_forecasts", pd.DataFrame({
            "series_id": "forecast.load.own", "valid_time": t, "value": values, "known_at": issued_at,
            "source": f"pipeline:{model_id}", "ingested_at": issued_at}))


def load_forecast(D: date, challenge_id: str, run_id: str | None = None) -> pd.Series:
    """96 (92/100) values of one forecast; run_id=None → the latest issued run for that day."""
    a = read_all()
    a = a[(a.challenge_id == str(challenge_id)) & (a.D == D.isoformat())]
    if run_id is None:
        if a.empty:
            raise LookupError(f"no forecast for challenge {challenge_id} on {D}")
        run_id = a.sort_values("issued_at").run_id.iloc[-1]
    a = a[a.run_id == run_id].sort_values("target_time")
    if a.empty:
        raise LookupError(f"no forecast for challenge {challenge_id} on {D} in run {run_id}")
    return pd.Series(a.value.to_numpy(), index=pd.DatetimeIndex(a.target_time), name=f"{challenge_id}:{run_id}")
