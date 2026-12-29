"""QA gate: findings per challenge; any 'block' finding makes that challenge unsubmittable for the run."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import challenges
from ..infoset import infoset
from ..lake import asof


@dataclass(frozen=True)
class Finding:
    level: str            # block | warn
    challenge_id: str
    rule: str
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def rules() -> dict:
    return yaml.safe_load((Path(__file__).parents[1] / "qa_rules.yaml").read_text())


def blocked(findings: list[Finding]) -> set[str]:
    return {f.challenge_id for f in findings if f.level == "block"}


def _freshness(cid: str, D: date) -> list[Finding]:
    spec = rules()["freshness"].get(cid)
    if not spec:
        return []
    until = infoset(cid, D).history_until
    out = []
    for sid in spec["series"]:
        s = asof.series(sid, until - pd.Timedelta(days=3), until)
        last = s.index.max() if len(s) else None
        if last is None or last < until - pd.Timedelta("1h"):        # last slot (15 min / 1 h) must be there
            out.append(Finding(spec["level"], cid, "freshness",
                               f"{sid} ends {last} but the information set allows data up to {until}"))
    return out


def sun_elevation(t: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Solar elevation in degrees (NOAA low-precision formulas, error ≪ 1°), t tz-aware."""
    t = t.tz_convert("UTC")
    hour = t.hour + t.minute / 60
    g = 2 * np.pi / 365 * (t.dayofyear - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    ha = np.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)))


def night_slots(D: date) -> np.ndarray:
    spec = rules()["solar_night"]
    t = challenges.slots(D)
    night = np.ones(len(t), bool)
    for lat, lon in spec["points"]:
        for edge in (t, t + pd.Timedelta("15min")):
            night &= np.asarray(sun_elevation(edge, lat, lon)) < spec["sun_below_deg"]
    return night


def check(D: date, forecasts: dict[str, np.ndarray], fallbacks: list[str] = (),
          previous: dict[str, np.ndarray] | None = None, failed_inputs: list[str] = (),
          failed_steps: list[str] = ()) -> list[Finding]:
    R, out = rules(), []
    n = len(challenges.slots(D))
    for cid, v in forecasts.items():
        target = challenges.get(cid)["target"]
        v = np.asarray(v, dtype=float)
        if len(v) != n:
            out.append(Finding("block", cid, "slots", f"{len(v)} values, {D} has {n} quarter-hours"))
            continue
        if not np.isfinite(v).all():
            out.append(Finding("block", cid, "finite", f"{int((~np.isfinite(v)).sum())} NaN/inf values"))
            continue
        b = R["bounds"][target]
        if v.min() < b["min"] or v.max() > b["max"]:
            out.append(Finding("block", cid, "bounds", f"range {v.min():.1f}…{v.max():.1f} outside [{b['min']}, {b['max']}]"))
        if target == "solar":
            night = night_slots(D)
            if (v[night] > R["solar_night"]["max_mw"]).any():
                out.append(Finding("block", cid, "solar_night", f"max {v[night].max():.0f} MW at night"))
        if previous and cid in previous and np.isfinite(previous[cid]).all():
            p = float(np.mean(previous[cid]))
            if abs(p) > 1e-9 and abs(v.mean() - p) / abs(p) > R["day_over_day_warn"]:
                out.append(Finding("warn", cid, "day_over_day", f"mean {v.mean():.1f} vs previous {p:.1f}"))
        out += _freshness(cid, D)
        for ds in sorted(set(failed_inputs) & set(R.get("inputs", {}).get(cid, []))):
            out.append(Finding("block", cid, "input_failed", f"{ds} failed in ingest (no fallback): stale input"))
        for st in failed_steps:
            out.append(Finding("block", cid, "step_failed", f"step '{st}' failed: inputs may be stale"))
    for fb in fallbacks:
        out.append(Finding("warn", "*", "fallback", fb))
    return out
