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
for p in (PIPELINE, PIPELINE / "forecasters"):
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


def build_payload(*, target_date: date, target_start, challenge_id: str, forecast_objective: str,
                  tz_name: str = "Europe/Berlin", **_) -> dict:
    """Starter hook (takes priority over transform_payload): we build the payload ourselves, so the starter's
    SMARD baseline is never computed (it fails when SMARD is late and does not support every target)."""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    cid = str(challenge_id).strip()
    if cid not in POINT:
        raise RuntimeError(f"challenge {cid} is not handled by pipeline/ (supported: {sorted(POINT, key=int)})")
    if str(forecast_objective).lower() not in ("point", "mean", ""):
        raise RuntimeError(f"challenge {cid}: only point forecasts are supported ({forecast_objective})")
    tz = ZoneInfo(tz_name or "Europe/Berlin")
    t0 = datetime.combine(target_date, datetime.min.time(), tz); t1 = datetime.combine(target_date + timedelta(days=1),
                                                                                       datetime.min.time(), tz)
    n = int((t1.astimezone(ZoneInfo("UTC")) - t0.astimezone(ZoneInfo("UTC"))) / timedelta(minutes=15))
    if n != 96:
        raise RuntimeError(f"{target_date} has {n} quarter-hours (DST day): not supported yet")
    y = forecast(cid, target_date)
    start = target_start.isoformat() if hasattr(target_start, "isoformat") else str(target_start)
    return {"challenge_id": cid, "target_start": start, "values": [round(float(v), 3) for v in y]}
