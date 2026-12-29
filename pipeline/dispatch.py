"""
challenge_id → live forecaster. Called by energy-arena-participate/custom_model.py (thin shim).

Only the point challenges below are supported; any other challenge id raises, so the starter's
run_daily_submissions.py can never send a baseline under our name by accident.
"""
from __future__ import annotations
import os, subprocess, sys
from datetime import date
from pathlib import Path
import numpy as np

PIPELINE = Path(__file__).resolve().parent
for p in (PIPELINE.parent, PIPELINE, PIPELINE / "forecasters"):          # repo root: `import pipeline.…`
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


FORECASTERS = PIPELINE / "forecasters"


def _run(script: str, *extra: str):
    """Each forecaster runs in its own Python process: the research folders all have a module named `common`
    (solar / wind / price), and the big feature tensors are freed after every target."""
    def f(D: date, refresh: bool) -> np.ndarray:
        out = PIPELINE / "artifacts" / "tmp" / f"{script[:-3]}{'_' + extra[0] if extra else ''}_{D}.npy"
        out.parent.mkdir(parents=True, exist_ok=True); out.unlink(missing_ok=True)
        cmd = [sys.executable, str(FORECASTERS / script), D.isoformat(), *extra, "--out", str(out)]
        env = {k: v for k, v in os.environ.items() if k != "WX_DAY1_LAST"}       # each forecaster sets its own cutoff
        if subprocess.run(cmd + ([] if refresh else ["--no_refresh"]), env=env).returncode or not out.exists():
            raise RuntimeError(f"{script} {' '.join(extra)} failed for {D} (see output above)")
        return np.load(out)
    return f


# challenge id: (name, forecaster, unit)
POINT = {
    "20": ("load", _run("load.py"), "MW"),
    "4": ("solar", _run("solar.py"), "MW"),
    "6": ("wind_onshore", _run("wind.py", "onshore"), "MW"),
    "64": ("wind_offshore", _run("wind.py", "offshore"), "MW"),
    "2": ("price", _run("price.py"), "EUR/MWh"),
}
REFRESH = {"on": True}          # run.py may switch data refresh off (e.g. for repeated local tests)


def forecast(challenge_id: str, D: date) -> np.ndarray:
    cid = str(challenge_id).strip()
    if cid not in POINT:
        raise RuntimeError(f"challenge {cid} is not handled by pipeline/ (supported: {sorted(POINT, key=int)})")
    y = np.asarray(POINT[cid][1](D, REFRESH["on"]), dtype=float)
    if y.shape != (96,) or not np.isfinite(y).all():
        raise RuntimeError(f"challenge {cid}: forecast must be 96 finite values, got {y.shape}")
    return y


def to_local_slots(values, D: date) -> np.ndarray:
    """Models predict on a 96-slot local grid. Map it onto the real quarter-hours of D (starter / Arena DST rules):
    spring 92 (local 02:00–02:45 skipped), autumn 100 (02:00–02:45 reused for the repeated hour)."""
    from pipeline.challenges import slots
    v = np.asarray(values, dtype=float)
    n = len(slots(D))
    if len(v) == n:
        return v
    if len(v) != 96:
        raise ValueError(f"{D}: expected 96 grid values or {n} slot values, got {len(v)}")
    if n == 92:
        return np.concatenate([v[:8], v[12:]])
    if n == 100:
        return np.concatenate([v[:12], v[8:12], v[12:]])
    raise ValueError(f"{D}: unexpected number of quarter-hours {n}")


def payload_from_values(challenge_id: str, D: date, values) -> dict:
    """Arena payload from stored or freshly computed values (no recomputation)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    cid = str(challenge_id).strip()
    if cid not in POINT:
        raise RuntimeError(f"challenge {cid} is not handled by pipeline/ (supported: {sorted(POINT, key=int)})")
    y = to_local_slots(values, D)
    if not np.isfinite(y).all():
        raise RuntimeError(f"challenge {cid}: non-finite values")
    start = datetime.combine(D, datetime.min.time(), ZoneInfo("Europe/Berlin")).isoformat()
    return {"challenge_id": cid, "target_start": start, "values": [round(float(x), 3) for x in y]}


def build_payload(*, target_date: date, target_start, challenge_id: str, forecast_objective: str,
                  tz_name: str = "Europe/Berlin", **_) -> dict:
    """Starter hook (takes priority over transform_payload): we build the payload ourselves, so the starter's
    SMARD baseline is never computed (it fails when SMARD is late and does not support every target)."""
    cid = str(challenge_id).strip()
    if str(forecast_objective).lower() not in ("point", "mean", ""):
        raise RuntimeError(f"challenge {cid}: only point forecasts are supported ({forecast_objective})")
    p = payload_from_values(cid, target_date, forecast(cid, target_date))
    p["target_start"] = target_start.isoformat() if hasattr(target_start, "isoformat") else str(target_start)
    return p
